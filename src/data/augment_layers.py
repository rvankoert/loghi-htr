# Imports

# > Standard Library
import random
import logging

# > Third party libraries
import elasticdeform
import numpy as np
from skimage.filters import threshold_otsu, threshold_sauvola
import tensorflow as tf
from data.gaussian_filter2d import gaussian_filter2d


class ShearXLayer(tf.keras.layers.Layer):
    def __init__(self, binary=False, **kwargs):
        super(ShearXLayer, self).__init__(**kwargs)
        self.fill_value = 1 if binary else 0

    @tf.function
    def call(self, inputs, training=None):
        """
        Apply shear transformation along the x-axis to the input image.

        This layer applies a shear transformation to the input image, creating
        an effect of slanting the shape of the image along the x-axis.

        Parameters
        ----------
        inputs : tf.Tensor
            Input image tensor. Can be either a 3-channel (RGB) or 4-channel
            (RGBA) image in tensor format.
        training : bool
            Whether layer will be used for training

        Returns
        -------
        tf.Tensor
            The image tensor after applying shear transformation along the
            x-axis.

        Example
        -------
        >>> input_image = tf.random.uniform(shape=[1, 256, 256, 3])
        >>> shear_layer = ShearXLayer()
        >>> sheared_image = shear_layer(input_image)
        """

        if not training:
            return inputs

        # Calculate random shear_factor
        shear_factor = tf.random.uniform(shape=[1], minval=-1.0, maxval=1.0)[0]

        # Define the shear matrix
        # shear_matrix = [1.0, shear_factor, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        shear_matrix = [1.0, shear_factor, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]

        # Get the dynamic shape of the input tensor
        input_shape = tf.shape(inputs)

        # Ensure output shape is the same as input shape for height and width
        output_shape = [input_shape[1], input_shape[2]]

        # Flatten the shear matrix for batch processing
        shear_matrix_tf = tf.reshape(
            tensor=tf.convert_to_tensor(shear_matrix, dtype=tf.dtypes.float32),
            shape=[1, 8]
        )

        # Apply the shear transformation
        sheared_image = tf.raw_ops.ImageProjectiveTransformV3(
            images=inputs,
            transforms=shear_matrix_tf,
            output_shape=output_shape,
            fill_value=self.fill_value,
            fill_mode="CONSTANT",
            interpolation="NEAREST")
        sheared_image = tf.cast(sheared_image, tf.float32)
        return sheared_image


class ElasticTransformLayer(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super(ElasticTransformLayer, self).__init__(**kwargs)
        self.sigma = 5
        self.points = 3
        self.order = 3
        self.mode = 'nearest'
        self.cval = 0.0
        # elasticdeform.deform_grid defaults to prefilter=True, which the
        # previous elasticdeform.tf.deform_grid call relied on; keep it so
        # the deformation is unchanged.
        self.prefilter = True

    @staticmethod
    def _deform_grid_npy(image, displacement, order, mode, cval,
                         prefilter, axis):
        """Same numpy computation as elasticdeform.tf.deform_grid (fwd).

        Runs under tf.numpy_function (PyFuncStateless kernel) instead of
        tf.py_function (EagerPyFunc), which leaks unboundedly per call in
        tf.data pipelines (tensorflow/tensorflow#35084, #51839, #61344).
        """
        if isinstance(mode, (np.ndarray, np.generic)):
            mode = mode.item()
        if isinstance(mode, bytes):
            mode = mode.decode()
        return elasticdeform.deform_grid(
            [image], displacement,
            order=int(order),
            mode=str(mode),
            cval=float(cval),
            prefilter=bool(prefilter),
            axis=(int(axis[0]), int(axis[1])))[0]

    @tf.function
    def call(self, inputs, training=None):
        """
        Apply elastic transformation to an image tensor.

        Parameters
        ----------
        inputs : tf.Tensor
            The original image tensor to be transformed. Can handle tensors of
            various shapes and channel numbers (e.g., grayscale, RGB, RGBA).
        training : bool
            Whether layer will be used for training

        Returns
        -------
        tf.Tensor
            The image tensor after applying elastic transformation.

        Notes
        -----
        - The `elasticdeform.deform_grid` function is used to apply the
        deformation (run through `tf.numpy_function`). It allows control over
        the axis of deformation and the interpolation order.
        - The deformation values are clipped to ensure they stay within the
        [0, 1] range, which is important for subsequent image processing
        layers.

        Example
        -------
        >>> elastic_layer = ElasticTransformLayer()
        >>> original_image_tensor = tf.random.uniform(shape=[1, 256, 256, 3])
        >>> transformed_image_tensor = elastic_layer(original_image_tensor)
        """

        if not training:
            return inputs

        # Hard set dtype to float32 because of compatibility
        inputs = tf.cast(inputs, tf.float32)

        # Random grid for elastic operation
        displacement_val = tf.random.normal(
            [2, self.points, self.points]) * self.sigma

        # Interpolation-order heavily influences result, operate on axis 1 and
        # 2, since 0 is batch and 3 is channel.
        # tf.numpy_function (PyFuncStateless kernel) instead of
        # tf.py_function (EagerPyFunc): the latter leaks unboundedly per call
        # in tf.data pipelines (tensorflow/tensorflow#35084, #51839, #61344).
        # The custom_gradient backward of elasticdeform.tf.deform_grid is dead
        # code here: no gradients ever flow through the data pipeline.
        x_deformed = tf.numpy_function(
            self._deform_grid_npy,
            [inputs, displacement_val, self.order, self.mode, self.cval,
             self.prefilter, (1, 2)],
            Tout=[inputs.dtype])

        # Ensure output normalization for further augments
        x_deformed = tf.clip_by_value(x_deformed,
                                      clip_value_min=0.0,
                                      clip_value_max=1.0)

        # HACK: Reshape to original shape to force a shape
        x_deformed = tf.reshape(x_deformed, tf.shape(inputs))

        return x_deformed


class DistortImageLayer(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super(DistortImageLayer, self).__init__(**kwargs)

    @tf.function
    def call(self, inputs, training=None):
        """
        This layer applies random JPEG quality changes to each image in the
        batch. It supports different processing for RGB and RGBA images.

        Parameters
        ----------
        inputs : tf.Tensor
            Batch of input images as a TensorFlow tensor. The images should be
            in the format of either RGB or RGBA.
        training : bool
            Whether layer will be used for training

        Returns
        -------
        tf.Tensor
            Batch of distorted images as a TensorFlow tensor, with the same
            shape and type as the input.
        """

        if not training:
            return inputs

        # Set data type to float32 for compatibility other layers
        inputs = tf.cast(inputs, tf.float32)

        def single_image_distort(img):
            # Process RGBA images
            if inputs.shape[-1] == 4:
                # Split RGB and Alpha channels
                rgb, alpha = img[..., :3], img[..., 3:]

                # Apply random JPEG quality to the RGB part
                rgb = tf.image.random_jpeg_quality(rgb,
                                                   min_jpeg_quality=50,
                                                   max_jpeg_quality=100)

                # Concatenate the RGB and Alpha channels back
                img = tf.concat([rgb, alpha], axis=-1)
            else:
                img = tf.image.random_jpeg_quality(img,
                                                   min_jpeg_quality=50,
                                                   max_jpeg_quality=100)
            return img

        # Apply the processing function to each image in the batch
        distorted_images = tf.map_fn(single_image_distort,
                                     inputs,
                                     fn_output_signature=inputs.dtype)
        return distorted_images


class RandomVerticalCropLayer(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super(RandomVerticalCropLayer, self).__init__(**kwargs)
        self.crop_factor = 0.75

    @tf.function
    def call(self, inputs, training=None):
        """
        Applies random crop to each image in the input batch.

        Parameters
        ----------
        inputs : tf.Tensor
            Input batch of images as a TensorFlow tensor.
        training : bool
            Whether layer will be used for training

        Returns
        -------
        tf.Tensor
            Batch of images after applying random crop.
        """

        if not training:
            return inputs

        # Get the dtype of the input tensor
        input_dtype = inputs.dtype

        # Get the original height and width of the images
        input_shape = tf.shape(inputs)
        height = input_shape[1]
        width = input_shape[2]
        channels = input_shape[3]

        # Generate a batch of random seeds, one per image in the batch
        seeds = tf.random.uniform(shape=[tf.shape(inputs)[0], 2], minval=0,
                                  maxval=2 ** 31 - 1, dtype=tf.int32)

        # Crop each image in the batch
        def crop_image(args):
            # Generate a random crop factor per image
            random_crop = tf.random.uniform(shape=[1],
                                            minval=0.6,
                                            maxval=1.0)[0]
            # Set crop attribute for reproducibility
            self.crop_factor = random_crop

            crop_height = tf.cast(random_crop * tf.cast(height,
                                                        tf.float32), tf.int32)

            # Define the crop size
            crop_size = (crop_height, width, channels)

            image, seed = args
            # Crop size is applied to all images in batch, seed is different
            # for each image in batch
            cropped = tf.image.stateless_random_crop(
                image, size=crop_size, seed=seed)

            # Cast back to the original dtype
            return tf.cast(cropped, input_dtype)

        # Ensure the output dtype matches the input
        cropped_images = tf.map_fn(crop_image, (inputs, seeds),
                                   fn_output_signature=input_dtype)

        return cropped_images


class ResizeWithPadLayer(tf.keras.layers.Layer):
    def __init__(self, target_height, target_width=None,
                 additional_width=None, binary=False, **kwargs):
        super(ResizeWithPadLayer, self).__init__(**kwargs)
        self.target_height = target_height

        self.target_width = target_width
        self.additional_width = additional_width
        if self.target_width is None and self.additional_width is None:
            raise ValueError("Either target_width or additional_width must be "
                             "specified")

        self.binary = binary

    def estimate_background_color(self, image):
        """
        Estimate the background color of an image by analyzing the mean color
        of its edges and additional middle sections. This approach aims to
        provide a more accurate background color estimation by considering
        various segments of the image.

        Parameters
        ----------
        image : tf.Tensor
            Input image tensor in the format [batch_size, height, width,
            channels].

        Returns
        -------
        tf.Tensor
            The estimated background color as a tensor.
        """
        # Define slices for the edges
        top_edge = image[:, 0:1, :, :]
        bottom_edge = image[:, -1:, :, :]
        left_edge = image[:, :, 0:1, :]
        right_edge = image[:, :, -1:, :]

        # Calculate indices for the middle sections
        height, width = tf.shape(image)[1], tf.shape(image)[2]
        mid_height_start, mid_height_end = height // 4, 3 * height // 4
        mid_width_start, mid_width_end = width // 4, 3 * width // 4

        # Sample from middle sections of the edges
        left_mid_sample = image[:, mid_height_start:mid_height_end, 0:1, :]
        right_mid_sample = image[:, mid_height_start:mid_height_end, -1:, :]
        top_mid_sample = image[:, 0:1, mid_width_start:mid_width_end, :]
        bottom_mid_sample = image[:, -1:, mid_width_start:mid_width_end, :]

        # Calculate mean colors of the samples
        samples_mean = tf.concat([
            tf.reduce_mean(sample, axis=[1, 2, 3], keepdims=True)
            for sample in [top_edge, bottom_edge, left_edge, right_edge,
                           left_mid_sample, right_mid_sample,
                           top_mid_sample, bottom_mid_sample]
        ], axis=0)

        # Estimate background color by averaging all mean colors
        background_color = tf.reduce_mean(samples_mean, axis=0, keepdims=False)

        return background_color

    @tf.function
    def call(self, inputs, training=None):
        """
        Resize and pad the input images.

        Parameters
        ----------
        inputs : tf.Tensor
            Input image tensor.
        training : bool
            Whether layer will be used for training

        Returns
        -------
        tf.Tensor
            Resized and padded image tensor.
        """

        # Skip processing if not training
        if not training:
            return inputs

        # Get the target width
        if self.target_width is None:
            width = tf.shape(inputs)[2]
            target_width = width + self.additional_width
        else:
            target_width = self.target_width

        # Resize image to the target height while maintaining aspect ratio
        resized_img = tf.image.resize(inputs, [self.target_height,
                                               target_width],
                                      preserve_aspect_ratio=True)

        # Pad the width of the image to the target width
        # Calculate the amount of padding required
        pad_width = target_width - tf.shape(resized_img)[2]
        left_pad = tf.cast(pad_width / 2, tf.int32)
        right_pad = pad_width - left_pad

        # Pad the height of the image to the target height
        pad_height = self.target_height - tf.shape(resized_img)[1]
        top_pad = tf.cast(pad_height / 2, tf.int32)
        bottom_pad = pad_height - top_pad

        padding = [[0, 0], [top_pad, bottom_pad],
                   [left_pad, right_pad], [0, 0]]

        if self.binary:
            # Estimate background color
            background_color = self.estimate_background_color(inputs)

            # Reduce it to a scalar of the same dtype
            background_color_scalar = tf.reduce_mean(background_color)

            # Ensure the scalar is the correct type, matching resized_img
            background_color_scalar = tf.cast(background_color_scalar,
                                              dtype=tf.float32)
        else:
            background_color_scalar = 0.0

        # Pad the image
        padded_img = tf.pad(resized_img, paddings=padding, mode="CONSTANT",
                            constant_values=background_color_scalar)
        padded_img = tf.cast(padded_img, tf.float32)
        return padded_img


class BinarizeLayer(tf.keras.layers.Layer):
    def __init__(self, method='otsu', window_size=7, channels=None, **kwargs):
        super(BinarizeLayer, self).__init__(**kwargs)
        self.method = method

        if method == 'sauvola':
            logging.warning("This implementation of Sauvola binarization is ineffecient and slow, "
                            "select Otsu for faster processing, but usually less accurate results.")
        elif method != 'otsu':
            raise ValueError(
                "Invalid binarization method. Supported methods are 'otsu' "
                "and 'sauvola'")

        self.window_size = window_size
        self.channels = channels

    @tf.function(reduce_retracing=True)
    def call(self, inputs):
        """
        Binarize the input tensor using either Otsu's or Sauvola's
        thresholding.

        Parameters
        ----------
        inputs : tf.Tensor
            Input image tensor.

        Returns
        -------
        tf.Tensor
            Binarized image tensor.
        """

        # Check input shape
        input_shape = inputs.shape

        if input_shape[-1] == 1:
            # Just take grayscale if it is already 1-channel
            processed_input = inputs
        else:
            # Set image to grayscale (take first 3 channels)
            processed_input = tf.image.rgb_to_grayscale(inputs[..., :3])

        # Convert tensor to float32 for thresholding
        processed_input = tf.cast(processed_input, tf.float32)

        # Apply the selected thresholding method
        if self.method == 'otsu':
            def otsu_thresh(image):
                thresh = threshold_otsu(image)
                return ((image > thresh) * 1).astype(np.float32)

            binarized = tf.numpy_function(otsu_thresh, [processed_input],
                                          tf.float32)

        elif self.method == 'sauvola':
            def sauvola_thresh(image):
                thresh = threshold_sauvola(image, window_size=self.window_size)
                return ((image > thresh) * 1).astype(np.float32)

            binarized = tf.numpy_function(sauvola_thresh, [processed_input],
                                          tf.float32)

        # Ensure output shape is set correctly after numpy_function
        binarized.set_shape(processed_input.shape)

        # Repeat the grayscale image across 3 or 4 channels for compatibility
        if self.channels == 3:
            binarized = tf.tile(binarized, [1, 1, 1, 3])
        elif self.channels == 4:
            binarized = tf.tile(binarized, [1, 1, 1, 4])

        # Convert the binary image to float32
        return tf.cast(binarized, tf.float32)


class InvertImageLayer(tf.keras.layers.Layer):
    def __init__(self, channels=None, p=0.5, **kwargs):
        super(InvertImageLayer, self).__init__(**kwargs)
        self.channels = channels
        self.p = p

    @tf.function
    def call(self, inputs, training=None):
        """
        Inverts the pixel values of the input tensor.

        Parameters
        ----------
        inputs : tf.Tensor
            Input image tensor.
        training : bool
            Whether layer will be used for training

        Returns
        -------
        tf.Tensor
            Inverted image tensor.
        """

        if not training:
            return inputs

        # Randomly invert the image
        if random.random() > self.p:
            return inputs

        # Determine max value based on the data type of the input tensor
        if inputs.dtype.is_integer:
            max_value = tf.convert_to_tensor(255, dtype=inputs.dtype)
        else:
            max_value = tf.convert_to_tensor(1.0, dtype=inputs.dtype)

        # If the image has 4 channels, handle alpha channel separately
        if self.channels == 4:
            channels = tf.split(inputs, num_or_size_splits=4, axis=-1)
            inverted_channels = [max_value - channel for channel in
                                 channels[:3]]
            inverted_channels.append(channels[3])
            return tf.concat(inverted_channels, axis=-1)
        else:
            return max_value - inputs


class BlurImageLayer(tf.keras.layers.Layer):
    def __init__(self, mild_blur=False, **kwargs):
        super(BlurImageLayer, self).__init__(**kwargs)
        self.mild_blur = mild_blur

    @tf.function
    def call(self, inputs, training=None):
        """
        Apply random Gaussian blur to the input tensor

        Parameters
        ----------
        inputs : tf.Tensor
            Input image tensor.
        training : bool
            Whether layer will be used for training

        Returns
        -------
        tf.Tensor
            Blurred image tensor.
        """

        if not training:
            return inputs

        if self.mild_blur:
            blur_factor = 1
        else:
            blur_factor = random.uniform(0.1, 2)
            if blur_factor < 0.5:
                return inputs
            # blur_factor = 0.1
            print(f"Blur factor: {blur_factor}")
            # blur_factor = np.clip(blur_factor, 0.0, 2.0)
        return gaussian_filter2d(inputs,
                                 filter_shape=(11, 11),
                                 sigma=blur_factor)


class RandomWidthLayer(tf.keras.layers.Layer):
    def __init__(self, binary=False, **kwargs):
        super(RandomWidthLayer, self).__init__(**kwargs)
        self.fill_value = 1 if binary else 0
        self.random_width_factor = 1.2

    @tf.function
    def call(self, inputs, training=None):
        """
        Adjusts image width randomly and maintains original dimensions by
        either compressing or padding the image.

        Parameters
        ----------
        inputs : tf.Tensor
            A 3D or 4D tensor representing a single image or a batch of images.
        training : bool
            Whether layer will be used for training

        Returns
        -------
        tf.Tensor
            Processed image tensor with original height and width. The output
            might be altered due to resizing and padding.

        Notes
        -----
        - This method randomly scales the image's width between 75% and 125% of
          the original, then compresses or pads it to the original width.
        - Padding uses a constant value of 1 for compatibility with
          binarization
        """

        if not training:
            return inputs

        # Get the width and height of the input image
        if inputs.ndim < 4:
            # When input does have a batch size dim
            original_width = tf.shape(inputs)[1]
            original_height = tf.shape(inputs)[0]
        else:
            # When input does not have a batch size dim
            original_width = tf.shape(inputs)[2]
            original_height = tf.shape(inputs)[1]

        def augment_image_width(input_img):
            # Generate a random width scaling factor between 0.75 and 1.25
            random_width = tf.random.uniform(
                shape=[1], minval=0.75, maxval=1.25)[0]

            # Set random_width factor
            self.random_width_factor = random_width

            # Scale the width of the image by the random factor
            random_width *= float(original_width)
            new_width = int(random_width)

            # Convert the image to float32 dtype
            image = tf.image.convert_image_dtype(input_img, dtype=tf.float32)

            # Resize image to new width while maintaining the original height
            resized_image = tf.image.resize(image,
                                            size=[original_height, new_width])
            return resized_image

        resized_images = tf.map_fn(augment_image_width, inputs,
                                   fn_output_signature=tf.float32)

        return resized_images

class InkCorrosionLayer(tf.keras.layers.Layer):
    def __init__(self, corrosion_strength=0.5, max_dilation=5, probability=0.10, **kwargs):
        super().__init__(**kwargs)
        self.corrosion_strength = corrosion_strength
        self.max_dilation = max_dilation
        self.probability = probability

    @tf.function
    def call(self, inputs, training=None):
        if not training:
            return inputs
        if tf.random.uniform([]) > self.probability:
            return inputs

        input_channels = inputs.shape[-1]

        # Convert to grayscale if needed
        if input_channels > 1:
            gray = tf.image.rgb_to_grayscale(inputs[..., :3])
        else:
            gray = inputs
        gray = tf.cast(gray, tf.float32) / 255.0

        # Binarize (Otsu threshold approximation)
        thresh = tf.reduce_mean(gray, axis=[0,1,2], keepdims=True)
        ink_mask = tf.cast(gray < thresh, tf.float32)

        # Random dilation
        ksize = tf.random.uniform([], minval=1, maxval=self.max_dilation+1, dtype=tf.int32)
        kernel = tf.ones((ksize, ksize, 1), dtype=tf.float32)
        dilated = tf.nn.dilation2d(
            ink_mask,
            filters=kernel,
            strides=[1,1,1,1],
            padding='SAME',
            data_format='NHWC',
            dilations=[1, 1, 1, 1]
        )

        # Random dark brown/black color per image
        batch = tf.shape(inputs)[0]
        rand_green = tf.random.uniform([batch, 1, 1, 1], 0.0, 0.7)
        color = tf.random.uniform([batch, 1, 1, 1], 0.1, 0.25)
        color_rgb = tf.concat([color, color * rand_green, tf.zeros_like(color)], axis=-1)

        corrosion_mask = dilated * self.corrosion_strength

        # Only apply corrosion where ink is present
        if input_channels == 1:
            base = tf.cast(inputs, tf.float32) / 255.0
            corroded = base * (1.0 - corrosion_mask * ink_mask) + color * corrosion_mask * ink_mask
            corroded = tf.clip_by_value(corroded, 0.0, 1.0)
            corroded = tf.cast(corroded * 255.0, inputs.dtype)
        else:
            base = tf.cast(inputs[..., :3], tf.float32) / 255.0
            corroded_rgb = base * (1.0 - corrosion_mask * ink_mask) + color_rgb * corrosion_mask * ink_mask
            corroded_rgb = tf.clip_by_value(corroded_rgb, 0.0, 1.0)
            corroded_rgb = tf.cast(corroded_rgb * 255.0, inputs.dtype)
            if input_channels == 4:
                corroded = tf.concat([corroded_rgb, inputs[..., 3:4]], axis=-1)
            else:
                corroded = corroded_rgb

        return corroded

class WaterDamageLayer(tf.keras.layers.Layer):
    def __init__(self, min_fade=0.3, max_fade=0.8, dirt_prob=0.15, **kwargs):
        super().__init__(**kwargs)
        self.min_fade = min_fade
        self.max_fade = max_fade
        self.dirt_prob = dirt_prob

    def get_ellipsoid_mask(self, batch_size, height, width):
        cy = tf.random.uniform([batch_size, 1, 1, 1], 0.3, 0.7) * tf.cast(height, tf.float32)
        cx = tf.random.uniform([batch_size, 1, 1, 1], 0.3, 0.7) * tf.cast(width, tf.float32)
        ay = tf.random.uniform([batch_size, 1, 1, 1], 0.2, 0.5) * tf.cast(height, tf.float32)
        ax = tf.random.uniform([batch_size, 1, 1, 1], 0.2, 0.5) * tf.cast(width, tf.float32)
        angle = tf.random.uniform([batch_size, 1, 1, 1], 0, 2 * np.pi)

        y = tf.range(height, dtype=tf.float32)
        x = tf.range(width, dtype=tf.float32)
        yy, xx = tf.meshgrid(y, x, indexing='ij')
        yy = tf.reshape(yy, [1, height, width, 1])
        xx = tf.reshape(xx, [1, height, width, 1])

        cos_a = tf.cos(angle)
        sin_a = tf.sin(angle)
        x_rot = (xx - cx) * cos_a + (yy - cy) * sin_a
        y_rot = -(xx - cx) * sin_a + (yy - cy) * cos_a

        mask = ((x_rot / ax) ** 2 + (y_rot / ay) ** 2) <= 1.0
        mask = tf.cast(mask, tf.float32)

        noise = tf.random.normal(tf.shape(mask), mean=0.0, stddev=0.15)
        mask = tf.clip_by_value(mask + noise, 0.0, 1.0)
        mask = tf.nn.avg_pool2d(mask, ksize=7, strides=1, padding='SAME')
        mask = tf.clip_by_value(mask, 0.0, 1.0)
        return mask

    @tf.function
    def call(self, inputs, training=None):
        if not training:
            return inputs

        orig_dtype = inputs.dtype
        inputs = tf.cast(inputs, tf.float32)

        batch_size = tf.shape(inputs)[0]
        height = tf.shape(inputs)[1]
        width = tf.shape(inputs)[2]
        channels = tf.shape(inputs)[3]

        mask = self.get_ellipsoid_mask(batch_size, height, width)

        fade = tf.random.uniform([batch_size, 1, 1, 1], self.min_fade, self.max_fade)
        faded = inputs * (1 - mask * fade) + 255.0 * (mask * fade)
        faded = tf.clip_by_value(faded, 0.0, 255.0)

        dirt_mask = tf.cast(
            tf.random.uniform(tf.shape(mask)) < self.dirt_prob, tf.float32
        ) * mask
        dirt = tf.random.uniform(tf.shape(faded), 0, 60) * dirt_mask
        faded = faded - dirt
        faded = tf.clip_by_value(faded, 0.0, 255.0)

        return tf.cast(faded, orig_dtype)

class BurnDamageLayer(tf.keras.layers.Layer):
    def __init__(self, burn_strength=0.5, burn_scale=0.2, **kwargs):
        super(BurnDamageLayer, self).__init__(**kwargs)
        self.burn_strength = burn_strength
        self.burn_scale = burn_scale

    @tf.function
    def call(self, inputs, training=None):
        if not training:
            return inputs

        # Convert to float32 and grayscale if needed
        x = tf.image.rgb_to_grayscale(inputs[..., :3]) if inputs.shape[-1] > 1 else inputs
        x = tf.cast(x, tf.float32)

        # Generate random burn damage mask (random blobs)
        batch, height, width, channels = tf.unstack(tf.shape(x))
        mask = tf.random.uniform([batch, height, width, 1], minval=0.0, maxval=1.0)
        mask = tf.nn.avg_pool2d(mask, ksize=5, strides=1, padding='SAME')
        mask = tf.cast(mask > self.burn_scale, tf.float32)

        # Apply burn damage: reduce intensity where mask is 1
        burn_damage = 1.0 - self.burn_strength * mask
        damaged = x * burn_damage + (1.0 - burn_damage)  # fade image

        # If input was RGB, tile back to 3 channels
        if inputs.shape[-1] == 3:
            damaged = tf.tile(damaged, [1, 1, 1, 3])
        elif inputs.shape[-1] == 4:
            # Keep alpha channel unchanged
            damaged = tf.tile(damaged, [1, 1, 1, 3])
            damaged = tf.concat([damaged, inputs[..., 3:4]], axis=-1)

        return tf.cast(damaged, inputs.dtype)

class RestaurationDamageLayer(tf.keras.layers.Layer):
    def __init__(self, restoration_strength=0.5, restoration_scale=0.2, **kwargs):
        super(RestaurationDamageLayer, self).__init__(**kwargs)
        self.restoration_strength = restoration_strength
        self.restoration_scale = restoration_scale

    @tf.function
    def call(self, inputs, training=None):
        if not training:
            return inputs

        # Convert to float32 and grayscale if needed
        x = tf.image.rgb_to_grayscale(inputs[..., :3]) if inputs.shape[-1] > 1 else inputs
        x = tf.cast(x, tf.float32)

        # Generate random restoration damage mask (random blobs)
        batch, height, width, channels = tf.unstack(tf.shape(x))
        mask = tf.random.uniform([batch, height, width, 1], minval=0.0, maxval=1.0)
        mask = tf.nn.avg_pool2d(mask, ksize=5, strides=1, padding='SAME')
        mask = tf.cast(mask > self.restoration_scale, tf.float32)

        # Apply restoration damage: increase intensity where mask is 1
        restoration_damage = 1.0 + self.restoration_strength * mask
        damaged = x * restoration_damage  # enhance image

        # If input was RGB, tile back to 3 channels
        if inputs.shape[-1] == 3:
            damaged = tf.tile(damaged, [1, 1, 1, 3])
        elif inputs.shape[-1] == 4:
            # Keep alpha channel unchanged
            damaged = tf.tile(damaged, [1, 1, 1, 3])
            damaged = tf.concat([damaged, inputs[..., 3:4]], axis=-1)

        return tf.cast(damaged, inputs.dtype)

class MaskingLayer(tf.keras.layers.Layer):
    def __init__(self, num_masks=5, min_mask_size=(0.1, 0.01), max_mask_size=(0.25, 0.05), fill_value=-10.0, **kwargs):
        """
        Initializes the MaskingLayer.

        Parameters
        ----------
        num_masks : int, optional
            The number of masks to apply to each image, by default 1.
        min_mask_size : tuple, optional
            The minimum size of the mask as a fraction of image dimensions (height, width), by default (0.1, 0.1).
        max_mask_size : tuple, optional
            The maximum size of the mask as a fraction of image dimensions (height, width), by default (0.25, 0.25).
        fill_value : float, optional
            The value to fill the masked area with, by default 0.0 (black).
        """
        super().__init__(**kwargs)
        self.num_masks = num_masks
        self.min_mask_size = min_mask_size
        self.max_mask_size = max_mask_size
        self.fill_value = fill_value

    @tf.function
    def call(self, inputs, training=None):
        """
        Applies random rectangular masks to the input images.

        Parameters
        ----------
        inputs : tf.Tensor
            Input batch of images as a TensorFlow tensor.
        training : bool, optional
            Whether the layer should behave in training mode, by default None.

        Returns
        -------
        tf.Tensor
            Batch of images with random masks applied.
        """
        if not training:
            return inputs

        def apply_mask(image):
            image_shape = tf.shape(image)
            image_height = image_shape[0]
            image_width = image_shape[1]

            masked_image = image

            for _ in tf.range(self.num_masks):
                # Determine mask size
                mask_height = tf.random.uniform(
                    [],
                    minval=tf.cast(image_height, tf.float32) * self.min_mask_size[0],
                    maxval=tf.cast(image_height, tf.float32) * self.max_mask_size[0],
                    dtype=tf.float32
                )
                mask_height = tf.cast(mask_height, tf.int32)

                mask_width = tf.random.uniform(
                    [],
                    minval=tf.cast(image_width, tf.float32) * self.min_mask_size[1],
                    maxval=tf.cast(image_width, tf.float32) * self.max_mask_size[1],
                    dtype=tf.float32
                )
                mask_width = tf.cast(mask_width, tf.int32)

                # Determine mask position (top-left corner)
                max_y = tf.maximum(1, image_height - mask_height)
                max_x = tf.maximum(1, image_width - mask_width)
                offset_y = tf.random.uniform([], 0, max_y, dtype=tf.int32)
                offset_x = tf.random.uniform([], 0, max_x, dtype=tf.int32)

                # Create a boolean mask for the area to be filled
                indices = tf.meshgrid(tf.range(offset_y, offset_y + mask_height),
                                      tf.range(offset_x, offset_x + mask_width),
                                      indexing='ij')
                indices = tf.stack(indices, axis=-1)
                indices = tf.reshape(indices, [-1, 2])

                bool_mask = tf.scatter_nd(indices, tf.ones(tf.shape(indices)[0], dtype=tf.bool), [image_height, image_width])
                bool_mask = tf.expand_dims(bool_mask, axis=-1)
                bool_mask = tf.tile(bool_mask, [1, 1, tf.shape(image)[-1]])

                # Cast fill_value to the image's dtype to prevent type mismatch
                fill_value = tf.cast(self.fill_value, image.dtype)
                masked_image = tf.where(bool_mask, fill_value, masked_image)

            return masked_image

        # Apply the masking function to each image in the batch
        return tf.map_fn(apply_mask, inputs, fn_output_signature=inputs.dtype)