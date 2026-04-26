"""
Advanced Object Detection using YOLOv8
Pre-trained on COCO dataset (80 object classes)
Supports multiple model sizes for speed/accuracy tradeoff
"""

import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2

class YOLODetector:
    """Object detector using YOLOv8 pre-trained on COCO"""
    
    def __init__(self, model_size='yolov8m', device=None):
        """
        Initialize YOLO detector
        
        Args:
            model_size: 'yolov8n' (nano/fastest), 'yolov8s' (small), 'yolov8m' (medium/balanced), 
                       'yolov8l' (large), 'yolov8x' (extra large/most accurate)
            device: 'cuda' or 'cpu'
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_size = model_size
        
        # Load pre-trained YOLOv8
        print(f"Loading YOLOv8 ({model_size})...")
        
        from ultralytics import YOLO
        
        # Model files
        model_map = {
            'yolov8n': 'yolov8n.pt',  # Nano - fastest
            'yolov8s': 'yolov8s.pt',  # Small
            'yolov8m': 'yolov8m.pt',  # Medium - balanced
            'yolov8l': 'yolov8l.pt',  # Large
            'yolov8x': 'yolov8x.pt'   # Extra large - most accurate
        }
        
        model_file = model_map.get(model_size, 'yolov8m.pt')
        self.model = YOLO(model_file)
        
        # Get class names (80 COCO classes)
        self.class_names = self.model.names
        
        print(f"✅ YOLOv8 loaded with {len(self.class_names)} classes")
        
    def detect(self, image, conf_threshold=0.25, iou_threshold=0.45, max_det=300):
        """
        Detect objects in image with detailed information
        
        Args:
            image: PIL Image or numpy array
            conf_threshold: Confidence threshold (0-1)
            iou_threshold: IoU threshold for NMS
            max_det: Maximum detections per image
            
        Returns:
            List of detections with detailed format:
            [{
                'bbox': (x1, y1, x2, y2),
                'label': str,
                'confidence': float,
                'class_id': int,
                'area': int,
                'center': (cx, cy),
                'width': int,
                'height': int
            }]
        """
        # Convert to numpy if PIL
        if isinstance(image, Image.Image):
            img_array = np.array(image)
        else:
            img_array = image
        
        # Run inference with verbose output
        results = self.model(
            img_array, 
            conf=conf_threshold, 
            iou=iou_threshold,
            max_det=max_det,
            verbose=False
        )
        
        # Parse results with detailed information
        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                conf = float(box.conf[0].cpu().numpy())
                cls = int(box.cls[0].cpu().numpy())
                label = self.class_names[cls]
                
                # Calculate additional info
                width = x2 - x1
                height = y2 - y1
                area = width * height
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                
                detections.append({
                    'bbox': (x1, y1, x2, y2),
                    'label': label,
                    'confidence': conf,
                    'class_id': cls,
                    'area': area,
                    'center': (center_x, center_y),
                    'width': width,
                    'height': height
                })
        
        return detections
    
    def draw_detections(self, image, detections, show_confidence=True):
        """
        Draw bounding boxes on image
        
        Args:
            image: PIL Image
            detections: List from detect()
            show_confidence: Show confidence scores
            
        Returns:
            PIL Image with boxes drawn
        """
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        image = image.copy()
        draw = ImageDraw.Draw(image)
        
        # Try to load font
        try:
            font = ImageFont.truetype("arial.ttf", 20)
        except:
            font = ImageFont.load_default()
        
        # Color map for different classes
        colors = self._get_colors()
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            label = det['label']
            confidence = det['confidence']
            class_id = det['class_id']
            
            # Get color for this class
            color = colors[class_id % len(colors)]
            
            # Draw box
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            
            # Prepare text
            if show_confidence:
                text = f"{label} {confidence:.0%}"
            else:
                text = label
            
            # Draw label background
            bbox = draw.textbbox((x1, y1 - 25), text, font=font)
            draw.rectangle(bbox, fill=color)
            draw.text((x1, y1 - 25), text, fill='white', font=font)
        
        return image
    
    def _get_colors(self):
        """Generate distinct colors for classes"""
        np.random.seed(42)
        colors = []
        for i in range(80):
            colors.append(tuple(np.random.randint(0, 255, 3).tolist()))
        return colors
    
    def get_detailed_summary(self, detections):
        """Get detailed detection statistics"""
        summary = {
            'total_objects': len(detections),
            'by_class': {},
            'avg_confidence': 0,
            'total_area': 0,
            'largest_object': None,
            'smallest_object': None
        }
        
        if not detections:
            return summary
        
        # Count by class
        for det in detections:
            label = det['label']
            summary['by_class'][label] = summary['by_class'].get(label, 0) + 1
        
        # Calculate statistics
        confidences = [d['confidence'] for d in detections]
        areas = [d['area'] for d in detections]
        
        summary['avg_confidence'] = sum(confidences) / len(confidences)
        summary['total_area'] = sum(areas)
        
        # Find largest and smallest
        largest_idx = areas.index(max(areas))
        smallest_idx = areas.index(min(areas))
        
        summary['largest_object'] = {
            'label': detections[largest_idx]['label'],
            'area': detections[largest_idx]['area'],
            'confidence': detections[largest_idx]['confidence']
        }
        
        summary['smallest_object'] = {
            'label': detections[smallest_idx]['label'],
            'area': detections[smallest_idx]['area'],
            'confidence': detections[smallest_idx]['confidence']
        }
        
        return summary


def load_yolo_detector(model_size='yolov8m'):
    """
    Load YOLO detector
    
    Args:
        model_size: 'yolov8n' (fastest), 'yolov8s', 'yolov8m' (balanced), 'yolov8l', 'yolov8x' (most accurate)
    
    Returns:
        YOLODetector instance
    """
    return YOLODetector(model_size=model_size)
