# Imports

# > Standard Library
import io
from typing import Tuple, Optional

# > Third party libraries
import numpy as np
import tensorflow as tf
from PIL import Image

# > Local dependencies
from utils.text import Tokenizer


def safe_decode_image_py(image_bytes, channels=3, expand_animations=False):
    """Callback for tf.numpy_function — PIL decode, NO nested TF ops.

    Workaround for the TF 2.21 StridedSlice race (stridedslice-error.md
    §14/§16): a numpy_function callback that runs nested eager TF work
    (tf.io.decode_image) on the shared default EagerExecutor misroutes
    tensors in the parallel map stage under load (~10% of runs). This
    callback does pure C/numpy work (PIL) under the GIL, so no nested TF
    execution happens — the race does not reproduce (0/60 micro-harness;
    0/180 no-nested-eager baseline). The tf.numpy_function wrapper is kept
    (not tf.py_function) to retain the a828c93 memory-leak fix.

    The channels=1 gray conversion is bit-exact vs tf.io.decode_image on
    8-bit images: it replicates libpng's png_do_rgb_to_gray, which TF
    invokes via png_set_rgb_to_gray(png, 1, 0.299, 0.587)
    (tensorflow/core/lib/png/png_io.cc) — coefficients 9797/19234/3737
    (truncated double*32768/100000), gray = (rc*R + gc*G + bc*B) >> 15
    (truncated), identity when R==G==B. Verified: 0 mismatches over
    54,865,986 pixels (1000 real job images).

    expand_animations is effectively ignored (PIL returns the first frame,
    matching tf.io.decode_image(expand_animations=False)); the only call
    site (load_image) passes False.

    Returns a numpy array (uint8, HxWxC) — the tf.numpy_function contract.
    """
    # tf.numpy_function passes numpy scalars or 0-d arrays; convert them to
    # Python types before use.
    if isinstance(image_bytes, (np.ndarray, np.generic)):
        image_bytes = image_bytes.item()
    if isinstance(channels, (np.ndarray, np.generic)):
        channels = int(channels)
    if isinstance(expand_animations, (np.ndarray, np.generic)):
        expand_animations = bool(expand_animations)
    try:
        img = Image.open(io.BytesIO(image_bytes))
        if channels == 1:
            rgb = np.array(img.convert("RGB"), dtype=np.int32)
            R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
            gray = np.where((R == G) & (R == B), R,
                            (9797 * R + 19234 * G + 3737 * B) >> 15)
            return gray.astype(np.uint8)[:, :, None]
        # Keep the alpha channel for 4-channel models; everything else is RGB.
        mode = "RGBA" if channels == 4 else "RGB"
        return np.array(img.convert(mode), dtype=np.uint8)
    except Exception:
        # Same corrupt/undecodable-image fallback as before: 64x64 zeros
        # (becomes 0.5 after the 0.5 - x/255 transform in load_image).
        # Catches Exception (not just tf's InvalidArgumentError): PIL raises
        # OSError/UnidentifiedImageError/etc. for corrupt data.
        return np.zeros((64, 64, channels), dtype=np.uint8)


def safe_decode_image(image_bytes, channels=3, expand_animations=False):
    # tf.numpy_function (PyFuncStateless kernel) instead of tf.py_function
    # (EagerPyFunc): the latter leaks unboundedly per call in tf.data
    # pipelines (tensorflow/tensorflow#35084, #51839, #61344).
    # NOTE (stridedslice-error.md §14): keep this callback TF-op-free.
    # PyFunc + nested eager TF work in the callback triggers the StridedSlice
    # race; the PIL decode above is the workaround (Option B).
    return tf.numpy_function(
        func=safe_decode_image_py,
        inp=[image_bytes, channels, expand_animations],
        Tout=tf.uint8
    )

class DataLoader:
    def __init__(self,
                 tokenizer: Tokenizer,
                 height: int = 64,
                 channels: int = 1,
                 augmentation_model: tf.keras.Model = None,
                 is_training: bool = True,
                 max_width: int = 99999):
        """
        Initializes the DataLoader.

        Parameters
        ----------
        tokenizer: Tokenizer
            The tokenizer used for encoding labels.
        height : int, optional
            The height of the preprocessed image (default is 64).
        channels : int, optional
            The number of channels in the image (default is 1).
        augmentation_model : tf.keras.Model, optional
            The augmentation model to be applied to the image (default is None).
        is_training : bool, optional
            Whether the model is in training mode (default is True).
        max_width : int, optional
            The maximum width of the preprocessed image. Lines wider than
            this are stretched to fit (default is 99999). Bounding this
            keeps the maximum batch (and thus memory) size predictable.
            Note that it must stay large enough for CTC decoding, i.e. at
            least 16 pixels per label character.
        """
        self.tokenizer = tokenizer
        self.height = height
        self.channels = channels
        self.augment_model = augmentation_model
        self.is_training = is_training
        self.max_width = max_width

    @tf.function
    def load_image(self, image_path: tf.Tensor) -> tf.Tensor:
        """
        Loads and preprocesses a single image.

        Parameters
        ----------
        image_path: tf.Tensor
            The path to the image file.

        Returns
        -------
        tf.Tensor
            The preprocessed image tensor.
        """
        # Load the image
        image_content = tf.io.read_file(image_path)

        # Decode the image (assuming images are in PNG format)
        image = safe_decode_image(image_content, channels=self.channels, expand_animations=False)
        image.set_shape([None, None, self.channels])  # Explicitly set shape

        # Resize and normalize the image. The width is capped at max_width
        # to keep the maximum batch (and memory) size predictable.
        image = tf.image.resize(
            image, [self.height, tf.constant(self.max_width, dtype=tf.int32)],
            preserve_aspect_ratio=True)
        # If the line is wider than max_width, the resize above also shrinks
        # the height to keep the aspect ratio. Stretch it back to
        # (height, max_width) in that case.
        image = tf.cond(
            tf.shape(image)[0] < self.height,
            lambda: tf.image.resize(
                image, [self.height, tf.constant(self.max_width, dtype=tf.int32)]),
            lambda: image)
        image = tf.cast(image, tf.float32) / 255.0

        if self.augment_model:
            # Add batch dimension (required for augmentation model)
            image = tf.expand_dims(image, 0)

            # Apply the augmentation model
            for layer in self.augment_model.layers:
                # Custom layer handling (assuming 'extra_resize_with_pad'
                # remains)
                if layer.name == "extra_resize_with_pad":
                    image = layer(image, training=True)
                else:
                    image = layer(image, training=self.is_training)

            # Remove batch dimension
            image = tf.squeeze(image, axis=0)

        # Center the image values around 0.5
        image = 0.5 - image

        # Transpose the image
        image = tf.transpose(image, perm=[1, 0, 2])
        image = tf.cast(image, tf.float32)
        return image

    @tf.function
    def process_sample(self, inputs) \
            -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        """
        Processes a single sample consisting of an image path, label, and sample weight.

        Parameters
        ----------
        inputs : Tuple[tf.Tensor, tf.Tensor, tf.Tensor]
            A tuple containing the image path, label, and sample weight.
        Returns
        -------
        Tuple[tf.Tensor, tf.Tensor, tf.Tensor]
            A tuple containing the preprocessed image, encoded label, and sample weight.
        """

        # Load and preprocess the image
        image = self.load_image(inputs[0])

        # Encode the label
        encoded_label = self.tokenizer(inputs[1])

        # Ensure the image width is sufficient for CTC decoding
        image = self._ensure_width_for_ctc(image, encoded_label)

        sample_weight = tf.strings.to_number(
            inputs[2], out_type=tf.float32)

        return image, encoded_label, sample_weight

    @tf.function
    def _ensure_width_for_ctc(self, image: tf.Tensor, encoded_label: tf.Tensor) -> tf.Tensor:
        """
        Ensures that the image width is sufficient for CTC decoding.

        Parameters
        ----------
        image : tf.Tensor
            The preprocessed image tensor.
        encoded_label : tf.Tensor
            The encoded label.

        Returns
        -------
        tf.Tensor
            The resized image tensor.
        """
        # Calculate the required width for the image
        required_width = tf.shape(encoded_label)[
            0] + tf.reduce_sum(tf.cast(tf.equal(encoded_label[:-1], encoded_label[1:]), tf.int32))

        # Convert to pixels
        pixels_per_column = 16
        required_width *= pixels_per_column

        # Pad the image if necessary
        current_width = tf.shape(image)[0]
        width_diff = required_width - current_width
        width_diff = tf.maximum(width_diff, 0)

        if width_diff > 0:
            padding = [[0, width_diff], [0, 0], [0, 0]]
            image = tf.pad(image, padding, mode='CONSTANT')

        return image
