"""
Object Detection from Segmentation Masks
Converts semantic segmentation to bounding box detection
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def segmentation_to_bboxes(segmentation_mask, semantic_labels=None, min_area=500):
    """
    Convert segmentation mask to bounding boxes
    
    Args:
        segmentation_mask: 2D numpy array with cluster IDs
        semantic_labels: Dict mapping cluster IDs to semantic names
        min_area: Minimum area for a valid object (pixels)
    
    Returns:
        List of detections: [{'bbox': (x, y, w, h), 'label': str, 'cluster_id': int, 'confidence': float}]
    """
    detections = []
    unique_clusters = np.unique(segmentation_mask)
    
    for cluster_id in unique_clusters:
        # Create binary mask for this cluster
        binary_mask = (segmentation_mask == cluster_id).astype(np.uint8) * 255
        
        # Find contours
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Filter small objects
            if area < min_area:
                continue
            
            # Get bounding box
            x, y, w, h = cv2.boundingRect(contour)
            
            # Calculate confidence based on area and compactness
            perimeter = cv2.arcLength(contour, True)
            compactness = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0
            confidence = min(0.99, 0.5 + (compactness * 0.4) + (min(area / 10000, 0.1)))
            
            # Get semantic label
            label = semantic_labels.get(int(cluster_id), f"Object_{cluster_id}") if semantic_labels else f"Cluster_{cluster_id}"
            
            detections.append({
                'bbox': (x, y, w, h),
                'label': label,
                'cluster_id': int(cluster_id),
                'confidence': float(confidence),
                'area': int(area)
            })
    
    return detections


def draw_bboxes(image, detections, show_confidence=True):
    """
    Draw bounding boxes on image
    
    Args:
        image: PIL Image or numpy array
        detections: List of detection dicts from segmentation_to_bboxes
        show_confidence: Whether to show confidence scores
    
    Returns:
        PIL Image with bounding boxes drawn
    """
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    
    image = image.copy()
    draw = ImageDraw.Draw(image)
    
    # Try to load a font, fallback to default
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except:
        font = ImageFont.load_default()
    
    # Color palette for different objects
    colors = [
        '#FF0000', '#00FF00', '#0000FF', '#FFFF00', '#FF00FF', '#00FFFF',
        '#FFA500', '#800080', '#008000', '#FFC0CB', '#A52A2A', '#808080'
    ]
    
    for i, det in enumerate(detections):
        x, y, w, h = det['bbox']
        label = det['label']
        confidence = det['confidence']
        
        # Select color
        color = colors[det['cluster_id'] % len(colors)]
        
        # Draw bounding box
        draw.rectangle([x, y, x + w, y + h], outline=color, width=3)
        
        # Prepare label text
        if show_confidence:
            text = f"{label} [{confidence:.0%}]"
        else:
            text = label
        
        # Draw label background
        bbox = draw.textbbox((x, y - 20), text, font=font)
        draw.rectangle(bbox, fill=color)
        
        # Draw label text
        draw.text((x, y - 20), text, fill='white', font=font)
    
    return image


def get_detection_summary(detections):
    """
    Get summary statistics of detections
    
    Returns:
        Dict with detection counts per label
    """
    summary = {}
    for det in detections:
        label = det['label']
        summary[label] = summary.get(label, 0) + 1
    
    return summary


def filter_detections(detections, min_confidence=0.5, labels_to_keep=None):
    """
    Filter detections by confidence and labels
    
    Args:
        detections: List of detection dicts
        min_confidence: Minimum confidence threshold
        labels_to_keep: List of label names to keep (None = keep all)
    
    Returns:
        Filtered list of detections
    """
    filtered = []
    
    for det in detections:
        # Check confidence
        if det['confidence'] < min_confidence:
            continue
        
        # Check label filter
        if labels_to_keep and det['label'] not in labels_to_keep:
            continue
        
        filtered.append(det)
    
    return filtered
