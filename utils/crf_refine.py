"""CRF refinement for edge-aware segmentation"""
import numpy as np
from PIL import Image

try:
    import pydensecrf.densecrf as dcrf
    from pydensecrf.utils import unary_from_softmax
    CRF_AVAILABLE = True
except ImportError:
    CRF_AVAILABLE = False

def crf_refine(image, probabilities, num_classes, iterations=5):
    """
    Apply CRF refinement for edge-aware segmentation
    
    Args:
        image: RGB image (H, W, 3) uint8
        probabilities: Class probabilities (num_classes, H, W) float32
        num_classes: Number of classes
        iterations: CRF iterations
    
    Returns:
        Refined segmentation mask (H, W)
    """
    if not CRF_AVAILABLE:
        # Fallback: return argmax
        return np.argmax(probabilities, axis=0)
    
    h, w = image.shape[:2]
    
    # Create CRF
    d = dcrf.DenseCRF2D(w, h, num_classes)
    
    # Unary potential
    U = unary_from_softmax(probabilities)
    d.setUnaryEnergy(U)
    
    # Pairwise potentials
    # Appearance kernel
    d.addPairwiseGaussian(sxy=3, compat=3)
    
    # Bilateral kernel (edge-aware)
    d.addPairwiseBilateral(sxy=80, srgb=13, rgbim=image, compat=10)
    
    # Inference
    Q = d.inference(iterations)
    Q = np.array(Q).reshape((num_classes, h, w))
    
    return np.argmax(Q, axis=0)

def simple_edge_refine(mask, image, kernel_size=3):
    """
    Simple edge refinement without CRF (fallback)
    Uses bilateral filtering concept
    """
    from scipy.ndimage import median_filter
    
    # Apply median filter to smooth while preserving edges
    refined = median_filter(mask, size=kernel_size)
    
    return refined
