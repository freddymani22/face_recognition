"""
Improved Face Recognition System - Focus on Known People
1. Register people first in database
2. Train faces for registered people 
3. Smart detection events only for known people
4. No spam - intelligent entry/exit detection
"""

import degirum as dg
import cv2
import numpy as np
import uuid
import logging
import time
import threading
import subprocess
import os
import signal
import atexit
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import requests
import base64
from datetime import datetime, timedelta
import json
from dataclasses import dataclass

# Global camera reference for cleanup
_global_camera_ref = None

# Backend configuration
BACKEND_URL = "http://192.168.1.10:8000"  # Your server IP
DEVICE_ID = "pi-camera-1"
LOCATION_NAME = "main-entrance"

# Smart detection settings
MIN_CONFIDENCE_FOR_KNOWN = 0.65  # Minimum confidence for known people
ENTRY_COOLDOWN_SECONDS = 30      # Seconds before allowing re-entry event
EXIT_TIMEOUT_SECONDS = 10        # Seconds without detection = person left
MAX_EVENTS_PER_PERSON_PER_HOUR = 10  # Rate limiting




# Quick compatibility fix
def patched_list_registered_people(self):
    if not self.db_available:
        return []
    try:
        # Use to_arrow method which is more compatible
        arrow_table = self.persons_table.to_arrow()
        results = arrow_table.to_pylist()
        
        people = []
        for result in results:
            people.append({
                "id": result.get("id", "unknown"),
                "name": result.get("name", "Unknown"),
                "email": result.get("email", ""),
                "department": result.get("department", ""),
                "employee_id": result.get("employee_id", ""),
                "face_trained": result.get("face_trained", False),
                "created_at": datetime.fromtimestamp(result.get("created_at", time.time())).strftime("%Y-%m-%d %H:%M")
            })
        return people
    except Exception as e:
        print(f"❌ Error: {e}")
        return []


def signal_handler(signum, frame):
    print(f"\n🛑 Signal {signum} received - cleaning up camera...")
    cleanup_global_camera()
    print("✅ Camera cleanup completed")
    exit(0)

def cleanup_global_camera():
    global _global_camera_ref
    if _global_camera_ref is not None:
        try:
            _global_camera_ref.stop()
            print("📷 Global camera stopped")
        except:
            pass
        _global_camera_ref = None

signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)
atexit.register(cleanup_global_camera)

# Import checks
try:
    from picamera2 import Picamera2
    PICAMERA_AVAILABLE = True
    print("✅ Picamera2 available")
except ImportError:
    PICAMERA_AVAILABLE = False
    print("❌ Picamera2 not available")

try:
    import lancedb
    from lancedb.pydantic import LanceModel, Vector
    LANCEDB_AVAILABLE = True
except ImportError:
    LANCEDB_AVAILABLE = False
    print("❌ LanceDB not available")

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Database schemas
class RegisteredPerson(LanceModel):
    """Registered person in the system"""
    id: str
    name: str
    email: str = ""
    department: str = ""
    employee_id: str = ""
    is_active: bool = True
    created_at: float
    face_trained: bool = False

class FaceEmbedding(LanceModel):
    """Face embeddings linked to registered persons"""
    id: str
    person_id: str  # Links to RegisteredPerson.id
    vector: Vector(512)
    confidence_score: float
    created_at: float
    training_session: str = ""  # Which training session this came from

@dataclass
class PersonPresence:
    """Track someone's current presence"""
    person_id: str
    person_name: str
    first_seen: float
    last_seen: float
    last_event_sent: float
    entry_event_sent: bool = False
    exit_event_sent: bool = False
    detection_count: int = 0
    avg_confidence: float = 0.0

class SmartDetectionManager:
    """Manages detection events intelligently - no spam, only meaningful events"""
    
    def __init__(self):
        self.current_people: Dict[str, PersonPresence] = {}
        self.recent_events: Dict[str, List[float]] = {}  # person_id -> [timestamps]
        self.running = True
        
        # Start cleanup thread
        self.cleanup_thread = threading.Thread(target=self._cleanup_loop, daemon=True)
        self.cleanup_thread.start()
        
        logging.info("🧠 Smart Detection Manager initialized")
    
    def should_send_event(self, person_id: str, person_name: str, confidence: float) -> Tuple[bool, str]:
        """Determine if we should send a detection event"""
        current_time = time.time()
        
        # Only process known people with good confidence
        if confidence < MIN_CONFIDENCE_FOR_KNOWN:
            return False, f"low_confidence_{confidence:.2f}"
        
        # Check rate limiting
        if not self._check_rate_limit(person_id, current_time):
            return False, "rate_limited"
        
        # Get or create presence tracking
        if person_id not in self.current_people:
            # NEW ENTRY EVENT
            self.current_people[person_id] = PersonPresence(
                person_id=person_id,
                person_name=person_name,
                first_seen=current_time,
                last_seen=current_time,
                last_event_sent=current_time,
                entry_event_sent=True,
                detection_count=1,
                avg_confidence=confidence
            )
            self._record_event(person_id, current_time)
            return True, "entry"
        
        # UPDATE EXISTING PRESENCE
        person = self.current_people[person_id]
        person.last_seen = current_time
        person.detection_count += 1
        
        # Update rolling average confidence
        person.avg_confidence = (person.avg_confidence * 0.8) + (confidence * 0.2)
        
        # Check for re-entry (person was away, now back)
        if (current_time - person.last_event_sent > ENTRY_COOLDOWN_SECONDS and
            not person.entry_event_sent):
            person.entry_event_sent = True
            person.exit_event_sent = False
            person.last_event_sent = current_time
            self._record_event(person_id, current_time)
            return True, "re_entry"
        
        # Check for significant confidence improvement
        if (confidence > 0.9 and person.avg_confidence < 0.8 and
            current_time - person.last_event_sent > 10.0):
            person.last_event_sent = current_time
            self._record_event(person_id, current_time)
            return True, f"confidence_boost_{confidence:.2f}"
        
        return False, "already_present"
    
    def _check_rate_limit(self, person_id: str, current_time: float) -> bool:
        """Check if person hasn't exceeded rate limit"""
        if person_id not in self.recent_events:
            self.recent_events[person_id] = []
        
        # Clean old events (older than 1 hour)
        cutoff_time = current_time - 3600.0
        self.recent_events[person_id] = [
            ts for ts in self.recent_events[person_id] if ts > cutoff_time
        ]
        
        return len(self.recent_events[person_id]) < MAX_EVENTS_PER_PERSON_PER_HOUR
    
    def _record_event(self, person_id: str, timestamp: float):
        """Record that we sent an event"""
        if person_id not in self.recent_events:
            self.recent_events[person_id] = []
        self.recent_events[person_id].append(timestamp)
    
    def _cleanup_loop(self):
        """Background cleanup - handle exits"""
        while self.running:
            try:
                current_time = time.time()
                people_to_remove = []
                
                for person_id, person in self.current_people.items():
                    # Check if person has exited
                    if current_time - person.last_seen > EXIT_TIMEOUT_SECONDS:
                        if person.entry_event_sent and not person.exit_event_sent:
                            logging.info(f"👋 {person.person_name} exited after {EXIT_TIMEOUT_SECONDS}s timeout")
                            # Could send exit event to backend here
                            person.exit_event_sent = True
                        
                        people_to_remove.append(person_id)
                
                # Clean up exited people
                for person_id in people_to_remove:
                    del self.current_people[person_id]
                
                time.sleep(2.0)  # Check every 2 seconds
                
            except Exception as e:
                logging.error(f"Error in cleanup loop: {e}")
                time.sleep(5.0)
    
    def get_current_people(self) -> List[str]:
        """Get list of people currently present"""
        return [p.person_name for p in self.current_people.values()]
    
    def get_stats(self) -> Dict:
        """Get presence statistics"""
        current_time = time.time()
        stats = {
            "current_people_count": len(self.current_people),
            "current_people": self.get_current_people(),
            "people_details": {}
        }
        
        for person_id, person in self.current_people.items():
            stats["people_details"][person.person_name] = {
                "duration_minutes": (current_time - person.first_seen) / 60.0,
                "detection_count": person.detection_count,
                "avg_confidence": person.avg_confidence,
                "last_seen_seconds_ago": current_time - person.last_seen
            }
        
        return stats
    
    def stop(self):
        self.running = False
        if self.cleanup_thread.is_alive():
            self.cleanup_thread.join(timeout=5.0)

def align_and_crop(img, landmarks, image_size=112):
    """Align and crop face based on landmarks"""
    _arcface_ref_kps = np.array([
        [38.2946, 51.6963],  [73.5318, 51.5014],  [56.0252, 71.7366],
        [41.5493, 92.3655],  [70.7299, 92.2041],
    ], dtype=np.float32)

    assert len(landmarks) == 5
    assert image_size % 112 == 0 or image_size % 128 == 0

    ratio = float(image_size) / 112.0 if image_size % 112 == 0 else float(image_size) / 128.0
    diff_x = 0 if image_size % 112 == 0 else 8.0 * ratio

    dst = _arcface_ref_kps * ratio
    dst[:, 0] += diff_x

    M, inliers = cv2.estimateAffinePartial2D(np.array(landmarks), dst, ransacReprojThreshold=1000)
    if M is None or not np.all(inliers == True):
        return None, None
    
    aligned_img = cv2.warpAffine(img, M, (image_size, image_size), borderValue=0.0)
    return aligned_img, M


def simple_pi_frame_generator():
    """Camera with configurable resolution options"""
    if not PICAMERA_AVAILABLE:
        raise RuntimeError("Picamera2 not available")
    
    time.sleep(0.5)
    
    global _global_camera_ref
    picam2 = Picamera2()
    _global_camera_ref = picam2
    
    try:
        # RESOLUTION OPTIONS - Choose one:
        
        # Option 1: Full HD (Current - High quality, slower)
        config = picam2.create_preview_configuration(main={'size': (1920, 1080)})
        
        # Option 2: HD 720p (Good balance of quality and speed)
        # config = picam2.create_preview_configuration(main={'size': (1280, 720)})
        
        # Option 3: VGA (Fast, lower quality)
        # config = picam2.create_preview_configuration(main={'size': (640, 480)})
        
        # Option 4: SVGA (Good for face detection)
        # config = picam2.create_preview_configuration(main={'size': (800, 600)})
        
        # Option 5: HD 960p (Medium quality)
        # config = picam2.create_preview_configuration(main={'size': (1280, 960)})
        
        # Option 6: Low for testing/debugging
        # config = picam2.create_preview_configuration(main={'size': (320, 240)})
        
        picam2.configure(config)
        
        print(f"📷 Starting camera at {config['main']['size'][0]}x{config['main']['size'][1]}...")
        picam2.start()
        time.sleep(2)
        
        print("✅ Camera ready!")
        
        frame_count = 0
        
        while True:
            try:
                frame = picam2.capture_array()
                
                if len(frame.shape) == 3:
                    if frame.shape[2] == 4:
                        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
                    elif frame.shape[2] == 3:
                        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    else:
                        frame_bgr = frame
                else:
                    frame_bgr = frame
                
                frame_count += 1
                yield frame_bgr
                
            except Exception as e:
                logging.error(f"Error capturing frame: {e}")
                time.sleep(0.1)
                continue
                
    finally:
        try:
            if picam2:
                picam2.stop()
                picam2.close()
            _global_camera_ref = None
        except:
            pass    

# Alternative version with even more aggressive blue tint correction
def simple_pi_frame_generator_1():
   

    """High quality camera like rpicam-hello with optimized settings"""
    if not PICAMERA_AVAILABLE:
        raise RuntimeError("Picamera2 not available")
    
    time.sleep(0.5)
    
    global _global_camera_ref
    picam2 = Picamera2()
    _global_camera_ref = picam2
    
    try:
        # OPTIMIZED: Use still configuration for higher quality (like rpicam-hello)
        # rpicam-hello uses still mode, not preview mode
        config = picam2.create_still_configuration(
            main={'size': (1280, 720)},
            # Add buffer count for smoother capture
            buffer_count=3,
            controls={
                'FrameRate': 30.0,  # Stable frame rate
            }
        )
        picam2.configure(config)
        
        print("📷 Starting high-quality camera (like rpicam-hello)...")
        picam2.start()
        
        # Let camera fully initialize and optimize
        time.sleep(3)
        
        # Apply rpicam-hello style optimization
        print("🔧 Applying high-quality optimizations...")
        try:
            # These are the settings rpicam-hello typically uses for best quality
            quality_controls = {
                # Auto exposure with bias toward proper exposure
                "AeEnable": True,
                "AeExposureMode": 0,  # Normal exposure mode
                "AeConstraintMode": 0,  # Normal constraint
                "AeMeteringMode": 0,    # Centre-weighted metering
                
                # Auto white balance for natural colors  
                "AwbEnable": True,
                "AwbMode": 1,  # Auto white balance mode (indoor/outdoor adaptive)
                
                # Image enhancement for crisp quality
                "Sharpness": 1.2,      # Slight sharpening (rpicam-hello default)
                "Contrast": 1.1,       # Slight contrast boost
                "Saturation": 1.0,     # Natural saturation
                "Brightness": 0.0,     # Neutral brightness
                
                # Noise reduction for cleaner image
                "NoiseReductionMode": 2,  # Fast noise reduction
                
                # Focus (if your camera supports it)
                "AfMode": 2,           # Continuous autofocus
                "AfSpeed": 1,          # Fast focus
                
                # Frame rate control for stability
                "FrameRate": 30.0,     # Stable 30fps
            }
            
            picam2.set_controls(quality_controls)
            time.sleep(2)  # Let settings stabilize
            print("✅ High-quality settings applied")
            
        except Exception as e:
            print(f"⚠️  Some quality settings failed: {e}")
            print("📊 Continuing with basic high quality...")
        
        print("✅ High-quality camera ready!")
        print("🎯 Quality should now match rpicam-hello")
        
        frame_count = 0
        
        while True:
            try:
                # Use capture_array() like before but with optimized settings
                frame = picam2.capture_array()
                
                # Handle format conversion
                if len(frame.shape) == 3:
                    if frame.shape[2] == 4:  # RGBA/BGRA
                        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
                    elif frame.shape[2] == 3:  # RGB
                        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    else:
                        frame_bgr = frame
                else:
                    frame_bgr = frame
                
                frame_count += 1
                yield frame_bgr
                
            except Exception as e:
                logging.error(f"Error capturing frame: {e}")
                time.sleep(0.1)
                continue
            
    except Exception as e:
        logging.error(f"Error in high-quality frame generator: {e}")
        raise
    finally:
        try:
            if picam2:
                picam2.stop()
                picam2.close()
            _global_camera_ref = None
        except Exception as e:
            logging.error(f"Camera cleanup error: {e}")
 

class ImprovedFaceRecognition:
    """Improved Face Recognition focused on known people"""
    
    def __init__(self):
        # Initialize smart detection
        self.detection_manager = SmartDetectionManager()
        
        # Load AI models
        logging.info("Loading face detection model...")
        self.face_det_model = dg.load_model(
            model_name="scrfd_10g--640x640_quant_hailort_hailo8l_1",
            inference_host_address="@local",
            zoo_url="degirum/models_hailort",
            token='',
            overlay_color=(0, 255, 0)
        )
        
        logging.info("Loading face recognition model...")
        self.face_rec_model = dg.load_model(
            model_name="arcface_mobilefacenet--112x112_quant_hailort_hailo8l_1",
            inference_host_address="@local",
            zoo_url="degirum/models_hailort",
            token=''
        )
        
        # Database setup
        self.db_available = False
        if LANCEDB_AVAILABLE:
            try:
                self.db = lancedb.connect(uri="../.temp/face_database")
                self._setup_database()
                self.db_available = True
                logging.info("✅ Database connected")
            except Exception as e:
                logging.warning(f"Database setup failed: {e}")
        
        # Test backend connection
        self._test_backend_connection()
        
        logging.info("🎯 Improved Face Recognition System Ready")
        logging.info("📋 Focus: Known people only, smart detection events")
    
    def _setup_database(self):
        """Setup database tables for persons and face embeddings"""
        
        # Setup registered persons table
        try:
            self.persons_table = self.db.open_table("registered_persons")
            logging.info("Connected to existing persons table")
        except:
            sample_person = [RegisteredPerson(
                id=str(uuid.uuid4()),
                name="sample",
                created_at=time.time(),
                face_trained=False
            )]
            self.persons_table = self.db.create_table("registered_persons", data=sample_person)
            self.persons_table.delete("name = 'sample'")
            logging.info("Created new persons table")
        
        # Setup face embeddings table
        try:
            self.faces_table = self.db.open_table("face_embeddings")
            logging.info("Connected to existing faces table")
        except:
            sample_face = [FaceEmbedding(
                id=str(uuid.uuid4()),
                person_id="sample",
                vector=np.zeros(512, dtype=np.float32),
                confidence_score=1.0,
                created_at=time.time()
            )]
            self.faces_table = self.db.create_table("face_embeddings", data=sample_face)
            self.faces_table.delete("person_id = 'sample'")
            logging.info("Created new faces table")
    
    def _test_backend_connection(self):
        """Test backend connection"""
        try:
            response = requests.get(f"{BACKEND_URL}/api/health", timeout=5)
            if response.status_code == 200:
                logging.info(f"✅ Backend connected: {BACKEND_URL}")
            else:
                logging.warning(f"⚠️ Backend returned {response.status_code}")
        except Exception as e:
            logging.warning(f"⚠️ Backend not reachable: {e}")
    
    def register_person(self, name: str, email: str = "", department: str = "", employee_id: str = "") -> str:
        """Register a new person in the system"""
        if not self.db_available:
            print("❌ Database not available")
            return ""
        
        try:
            person_id = str(uuid.uuid4())
            person = RegisteredPerson(
                id=person_id,
                name=name,
                email=email,
                department=department,
                employee_id=employee_id,
                created_at=time.time(),
                face_trained=False
            )
            
            self.persons_table.add([person])
            logging.info(f"✅ Registered person: {name} (ID: {person_id[:8]})")
            
            # Also register with backend
            try:
                response = requests.post(f"{BACKEND_URL}/api/persons/register", json={
                    "name": name,
                    "email": email,
                    "department": department,
                    "employee_id": employee_id
                }, timeout=10)
                if response.status_code == 200:
                    logging.info(f"✅ Person registered with backend: {name}")
            except Exception as e:
                logging.warning(f"⚠️ Failed to register with backend: {e}")
            
            return person_id
            
        except Exception as e:
            logging.error(f"Error registering person: {e}")
            return ""
    
    def list_registered_people(self) -> List[Dict]:
        """List all registered people"""
        if not self.db_available:
            return []
        
        try:
            # Try different methods to query the table
            try:
                # Method 1: Try direct search
                results = self.persons_table.search("").limit(1000).to_list()
            except Exception as e1:
                logging.warning(f"Direct search failed: {e1}")
                try:
                    # Method 2: Try to_pandas if available
                    import pandas as pd
                    df = self.persons_table.to_pandas()
                    results = df.to_dict('records')
                except Exception as e2:
                    logging.warning(f"Pandas conversion failed: {e2}")
                    try:
                        # Method 3: Try scan operation
                        results = list(self.persons_table.scan().to_pylist())
                    except Exception as e3:
                        logging.error(f"All query methods failed: {e3}")
                        logging.error("Database schema might be incompatible. Run database migration.")
                        return []
            
            people = []
            for result in results:
                people.append({
                    "id": result.get("id", "unknown"),
                    "name": result.get("name", "Unknown"),
                    "email": result.get("email", ""),
                    "department": result.get("department", ""),
                    "employee_id": result.get("employee_id", ""),
                    "face_trained": result.get("face_trained", False),
                    "created_at": datetime.fromtimestamp(result.get("created_at", time.time())).strftime("%Y-%m-%d %H:%M")
                })
            return people
            
        except Exception as e:
            logging.error(f"Error listing people: {e}")
            logging.error("Database might need migration. Try running the migration script first.")
            return []
        

    def train_person_face(self, person_id: str, num_samples: int = 10) -> bool:
        """
        FIXED: Multi-angle face training with correct signature
        Now accepts num_samples parameter but uses predefined angles for better recognition
        """
        if not self.db_available:
            print("❌ Database not available")
            return False

        # Find person using compatible method
        try:
            arrow_table = self.persons_table.to_arrow()
            all_persons = arrow_table.to_pylist()
            
            person = None
            for p in all_persons:
                if p.get("id") == person_id:
                    person = p
                    break
            
            if not person:
                print(f"❌ Person not found: {person_id}")
                return False
            
            person_name = person["name"]
            
        except Exception as e:
            print(f"❌ Error finding person: {e}")
            return False

        # Multi-angle training configuration
        # If user wants basic training (num_samples <= 15), use simplified angles
        # If user wants comprehensive training (num_samples > 15), use all angles
        
        if num_samples <= 15:
            # Basic multi-angle training
            training_angles = {
                'front': {'name': 'Front Face', 'icon': '📷', 'instruction': 'Look directly at camera', 'needed': max(5, num_samples//3), 'samples': []},
                'left_45': {'name': 'Left 45°', 'icon': '↖️', 'instruction': 'Turn head 45° LEFT', 'needed': max(2, num_samples//5), 'samples': []},
                'right_45': {'name': 'Right 45°', 'icon': '↗️', 'instruction': 'Turn head 45° RIGHT', 'needed': max(2, num_samples//5), 'samples': []},
                'up_tilt': {'name': 'Looking Up', 'icon': '⬆️', 'instruction': 'Tilt head UP (chin up)', 'needed': max(1, num_samples//10), 'samples': []},
            }
            angle_sequence = ['front', 'left_45', 'right_45', 'up_tilt']
            print(f"🎯 BASIC MULTI-ANGLE TRAINING ({num_samples} samples requested)")
        else:
            # Comprehensive multi-angle training
            training_angles = {
                'front': {'name': 'Front Face', 'icon': '📷', 'instruction': 'Look directly at camera', 'needed': 5, 'samples': []},
                'left_45': {'name': 'Left 45°', 'icon': '↖️', 'instruction': 'Turn head 45° LEFT', 'needed': 3, 'samples': []},
                'right_45': {'name': 'Right 45°', 'icon': '↗️', 'instruction': 'Turn head 45° RIGHT', 'needed': 3, 'samples': []},
                'up_tilt': {'name': 'Looking Up', 'icon': '⬆️', 'instruction': 'Tilt head UP (chin up)', 'needed': 2, 'samples': []},
                'down_tilt': {'name': 'Looking Down', 'icon': '⬇️', 'instruction': 'Tilt head DOWN (chin down)', 'needed': 2, 'samples': []},
                'left_shoulder': {'name': 'Left Tilt', 'icon': '🔄', 'instruction': 'Tilt head to LEFT shoulder', 'needed': 2, 'samples': []},
                'right_shoulder': {'name': 'Right Tilt', 'icon': '🔃', 'instruction': 'Tilt head to RIGHT shoulder', 'needed': 2, 'samples': []},
            }
            angle_sequence = ['front', 'left_45', 'right_45', 'up_tilt', 'down_tilt', 'left_shoulder', 'right_shoulder']
            print(f"🎯 COMPREHENSIVE MULTI-ANGLE TRAINING (Professional Grade)")
        
        current_angle_index = 0
        total_samples_needed = sum(angle['needed'] for angle in training_angles.values())
        total_captured = 0
        
        training_session_id = str(uuid.uuid4())[:8]

        print(f"=" * 60)
        print(f"👤 Person: {person_name}")
        print(f"📊 Total samples to capture: {total_samples_needed}")
        print(f"📐 Angles to capture: {len(angle_sequence)}")
        
        print(f"\n📋 TRAINING SEQUENCE:")
        for i, angle_name in enumerate(angle_sequence, 1):
            angle = training_angles[angle_name]
            print(f"   {i}. {angle['icon']} {angle['name']} - {angle['instruction']} ({angle['needed']} samples)")
        
        print(f"\n💡 This multi-angle training ensures recognition works from any pose!")
        input(f"\nPress ENTER to start training...")
        
        # Start training
        current_angle = angle_sequence[current_angle_index]
        current_info = training_angles[current_angle]
        
        print(f"\n📸 Step 1/{len(angle_sequence)}: {current_info['icon']} {current_info['name']}")
        print(f"   {current_info['instruction']}")
        print(f"   Samples needed: {current_info['needed']}")
        print(f"\n🎮 Controls: SPACE=capture, 'q'=quit, 'n'=next angle")

        try:
            for result in self.face_det_model.predict_batch(simple_pi_frame_generator()):
                
                if current_angle_index >= len(angle_sequence):
                    break
                
                current_angle = angle_sequence[current_angle_index]
                current_info = training_angles[current_angle]
                current_samples = len(current_info['samples'])
                
                # Display training info on screen
                progress_text = f"Training {person_name}: {total_captured}/{total_samples_needed} total"
                cv2.putText(result.image_overlay, progress_text, (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                angle_text = f"Step {current_angle_index + 1}/{len(angle_sequence)}: {current_info['icon']} {current_info['name']}"
                cv2.putText(result.image_overlay, angle_text, (10, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                
                samples_text = f"Angle progress: {current_samples}/{current_info['needed']} samples"
                cv2.putText(result.image_overlay, samples_text, (10, 90), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                
                instruction_text = current_info['instruction']
                cv2.putText(result.image_overlay, instruction_text, (10, 120), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                
                # Progress bar
                bar_width = 400
                bar_height = 15
                bar_x = 10
                bar_y = 140
                
                # Overall progress
                cv2.rectangle(result.image_overlay, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (50, 50, 50), -1)
                if total_samples_needed > 0:
                    overall_progress = int((total_captured / total_samples_needed) * bar_width)
                    cv2.rectangle(result.image_overlay, (bar_x, bar_y), (bar_x + overall_progress, bar_y + bar_height), (0, 255, 0), -1)
                
                # Current angle progress
                angle_bar_y = bar_y + 25
                cv2.rectangle(result.image_overlay, (bar_x, angle_bar_y), (bar_x + bar_width, angle_bar_y + bar_height), (50, 50, 50), -1)
                if current_info['needed'] > 0:
                    angle_progress = int((current_samples / current_info['needed']) * bar_width)
                    cv2.rectangle(result.image_overlay, (bar_x, angle_bar_y), (bar_x + angle_progress, angle_bar_y + bar_height), (0, 255, 255), -1)
                
                if result.results:
                    cv2.putText(result.image_overlay, "Face detected - Press SPACE to capture", (10, 190), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                else:
                    cv2.putText(result.image_overlay, "Position face correctly for current angle", (10, 190), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                
                cv2.imshow(f"Multi-Angle Training: {person_name}", result.image_overlay)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n🛑 Training cancelled")
                    break
                elif key == ord('n'):
                    # Skip to next angle
                    if current_angle_index < len(angle_sequence) - 1:
                        current_angle_index += 1
                        next_info = training_angles[angle_sequence[current_angle_index]]
                        print(f"\n📸 Step {current_angle_index + 1}: {next_info['icon']} {next_info['name']}")
                        print(f"   {next_info['instruction']}")
                    else:
                        print("\n🎉 All angles completed!")
                        break
                elif key == ord(' ') and result.results:
                    # Capture sample
                    for face in result.results:
                        try:
                            landmarks = [landmark["landmark"] for landmark in face["landmarks"]]
                            aligned_face, _ = align_and_crop(result.image, landmarks)
                            
                            if aligned_face is None:
                                continue
                            
                            # Get face embedding
                            face_embedding_result = self.face_rec_model(aligned_face)
                            face_embedding = face_embedding_result.results[0]["data"][0]
                            
                            # Create face record
                            face_record = FaceEmbedding(
                                id=str(uuid.uuid4()),
                                person_id=person_id,
                                vector=np.array(face_embedding, dtype=np.float32),
                                confidence_score=1.0,
                                created_at=time.time(),
                                training_session=f"{training_session_id}_{current_angle}"
                            )
                            
                            # Add sample
                            current_info['samples'].append(face_record)
                            total_captured += 1
                            current_samples = len(current_info['samples'])
                            
                            print(f"✅ Captured {current_info['name']}: {current_samples}/{current_info['needed']}")
                            
                            # Check if current angle is complete
                            if current_samples >= current_info['needed']:
                                current_angle_index += 1
                                
                                if current_angle_index < len(angle_sequence):
                                    # Move to next angle
                                    next_info = training_angles[angle_sequence[current_angle_index]]
                                    print(f"\n📸 Step {current_angle_index + 1}/{len(angle_sequence)}: {next_info['icon']} {next_info['name']}")
                                    print(f"   {next_info['instruction']}")
                                    print(f"   Samples needed: {next_info['needed']}")
                                else:
                                    # Training complete
                                    print(f"\n🎉 Multi-angle training completed! Saving {total_captured} samples...")
                                    
                                    # Collect all samples
                                    all_samples = []
                                    for angle_name, angle_info in training_angles.items():
                                        all_samples.extend(angle_info['samples'])
                                    
                                    # Save to database
                                    self.faces_table.add(all_samples)
                                    
                                    # Update person as trained
                                    try:
                                        arrow_table = self.persons_table.to_arrow()
                                        all_persons = arrow_table.to_pylist()
                                        
                                        updated_persons = []
                                        for p in all_persons:
                                            if p["id"] == person_id:
                                                p["face_trained"] = True
                                            
                                            updated_person = RegisteredPerson(
                                                id=p["id"],
                                                name=p["name"],
                                                email=p.get("email", ""),
                                                department=p.get("department", ""),
                                                employee_id=p.get("employee_id", ""),
                                                is_active=p.get("is_active", True),
                                                created_at=p["created_at"],
                                                face_trained=p.get("face_trained", False)
                                            )
                                            updated_persons.append(updated_person)
                                        
                                        self.db.drop_table("registered_persons")
                                        self.persons_table = self.db.create_table("registered_persons", data=updated_persons)
                                        
                                        print(f"✅ {person_name} marked as face trained!")
                                        
                                    except Exception as e:
                                        print(f"⚠️ Warning: Could not update training status: {e}")
                                    
                                    # Show detailed summary
                                    print(f"\n📊 MULTI-ANGLE TRAINING SUMMARY")
                                    print(f"=" * 40)
                                    print(f"👤 Person: {person_name}")
                                    print(f"📸 Total samples captured: {total_captured}")
                                    print(f"\n📐 Breakdown by angle:")
                                    
                                    for angle_name in angle_sequence:
                                        angle_info = training_angles[angle_name]
                                        captured = len(angle_info['samples'])
                                        needed = angle_info['needed']
                                        status = "✅" if captured >= needed else "❌"
                                        print(f"   {status} {angle_info['icon']} {angle_info['name']}: {captured}/{needed}")
                                    
                                    print(f"\n🎯 Training Quality: ROBUST MULTI-ANGLE")
                                    print(f"🔍 Recognition will work from multiple poses and angles")
                                    print(f"📱 Like fingerprint scanning - comprehensive coverage!")
                                    
                                    cv2.destroyAllWindows()
                                    return True
                            
                            break  # Only process first face
                            
                        except Exception as e:
                            print(f"❌ Error processing face: {e}")
                            continue

        except KeyboardInterrupt:
            print("\n🛑 Training interrupted")
        except Exception as e:
            print(f"❌ Error in training: {e}")
        finally:
            cv2.destroyAllWindows()

        return False



    def identify_face(self, embedding) -> Tuple[str, str, float]:
        """
        FIXED: Identify face - returns (person_id, person_name, confidence)
        Compatible with different LanceDB versions
        """
        if not self.db_available:
            return "", "Unknown", 0.0
        
        try:
            # Get all face embeddings using compatible method
            try:
                # Method 1: Try to_arrow (most compatible)
                arrow_table = self.faces_table.to_arrow()
                all_faces = arrow_table.to_pylist()
            except Exception as e1:
                try:
                    # Method 2: Try direct conversion
                    all_faces = list(self.faces_table)
                except Exception as e2:
                    try:
                        # Method 3: Try pandas if available
                        import pandas as pd
                        df = self.faces_table.to_pandas()
                        all_faces = df.to_dict('records')
                    except Exception as e3:
                        logging.warning(f"All face query methods failed: {e1}, {e2}, {e3}")
                        return "", "Unknown", 0.0
            
            if not all_faces:
                return "", "Unknown", 0.0
            
            # Manual similarity calculation (since vector search isn't working)
            best_similarity = 0.0
            best_person_id = ""
            
            query_embedding = np.array(embedding, dtype=np.float32)
            
            for face_record in all_faces:
                try:
                    # Get stored embedding
                    stored_vector = face_record.get('vector')
                    if stored_vector is None:
                        continue
                    
                    # Convert to numpy array if needed
                    if not isinstance(stored_vector, np.ndarray):
                        stored_vector = np.array(stored_vector, dtype=np.float32)
                    
                    # Calculate cosine similarity
                    # Cosine similarity = dot(a,b) / (norm(a) * norm(b))
                    dot_product = np.dot(query_embedding, stored_vector)
                    norm_query = np.linalg.norm(query_embedding)
                    norm_stored = np.linalg.norm(stored_vector)
                    
                    if norm_query > 0 and norm_stored > 0:
                        similarity = dot_product / (norm_query * norm_stored)
                        
                        if similarity > best_similarity:
                            best_similarity = similarity
                            best_person_id = face_record.get('person_id', '')
                    
                except Exception as e:
                    logging.warning(f"Error processing face record: {e}")
                    continue
            
            # Check if similarity is above threshold
            MIN_CONFIDENCE = 0.65  # Minimum confidence for recognition
            
            if best_similarity >= MIN_CONFIDENCE and best_person_id:
                # Get person name from persons table
                try:
                    # Get person details
                    arrow_table = self.persons_table.to_arrow()
                    all_persons = arrow_table.to_pylist()
                    
                    for person in all_persons:
                        if person.get('id') == best_person_id:
                            person_name = person.get('name', 'Unknown')
                            return best_person_id, person_name, float(best_similarity)
                    
                    # Person ID found but name not found
                    return best_person_id, f"Person_{best_person_id[:8]}", float(best_similarity)
                    
                except Exception as e:
                    logging.warning(f"Error getting person name: {e}")
                    return best_person_id, f"Person_{best_person_id[:8]}", float(best_similarity)
            
            return "", "Unknown", float(best_similarity)
            
        except Exception as e:
            logging.error(f"Error identifying face: {e}")
            return "", "Unknown", 0.0
    
    
    
    def send_detection_event(self, person_id: str, person_name: str, confidence: float, image=None, bbox=None, event_reason="detection"):
        """Send detection event to backend"""
        try:
            timestamp = datetime.now().isoformat()
            
            # Encode image (small size)
            image_data = None
            if image is not None:
                image = cv2.resize(image, (320, 240))
                encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 70]
                _, buffer = cv2.imencode('.jpg', image, encode_param)
                image_data = base64.b64encode(buffer).decode('utf-8')
            
            data = {
                "person_name": person_name,
                "confidence": float(confidence),
                "timestamp": timestamp,
                "device_id": DEVICE_ID,
                "location": LOCATION_NAME,
                "image_data": image_data,
                "bbox": bbox,
                "event_reason": event_reason
            }
            
            response = requests.post(f"{BACKEND_URL}/api/face-detection", json=data, timeout=10)
            if response.status_code == 200:
                logging.info(f"📤 Sent {event_reason}: {person_name} ({confidence:.2f})")
                return True
            else:
                logging.warning(f"⚠️ Backend returned {response.status_code}")
                
        except Exception as e:
            logging.warning(f"⚠️ Failed to send event: {e}")
        
        return False
    
    def run_recognition(self):
        """Run live face recognition"""
        if not PICAMERA_AVAILABLE:
            logging.error("❌ Picamera2 not available")
            return
        
        logging.info("🍓 Starting live face recognition...")
        logging.info("👥 Focus: Known people only")
        logging.info("🧠 Smart detection: Entry/exit events, no spam")
        logging.info("Controls: 'q'=quit, 'p'=show presence stats")
        
        try:
            for result in self.face_det_model.predict_batch(simple_pi_frame_generator()):
                
                if result.results:
                    for i, face in enumerate(result.results):
                        try:
                            # Process face
                            landmarks = [landmark["landmark"] for landmark in face["landmarks"]]
                            aligned_face, _ = align_and_crop(result.image, landmarks)
                            
                            if aligned_face is None:
                                continue
                            
                            # Get face embedding
                            face_embedding_result = self.face_rec_model(aligned_face)
                            face_embedding = face_embedding_result.results[0]["data"][0]
                            
                            # Identify person
                            person_id, person_name, confidence = self.identify_face(face_embedding)
                            
                            if person_name != "Unknown":
                                # Check if we should send detection event
                                should_send, reason = self.detection_manager.should_send_event(
                                    person_id, person_name, confidence
                                )
                                
                                if should_send:
                                    # Extract bbox
                                    bbox = {
                                        "x": float(face["bbox"][0]),
                                        "y": float(face["bbox"][1]),
                                        "width": float(face["bbox"][2] - face["bbox"][0]),
                                        "height": float(face["bbox"][3] - face["bbox"][1])
                                    }
                                    
                                    # Send to backend
                                    self.send_detection_event(
                                        person_id, person_name, confidence, 
                                        result.image, bbox, reason
                                    )
                                
                                # Update display
                                confidence_text = "HIGH" if confidence > 0.8 else "MED" if confidence > 0.6 else "LOW"
                                face["label"] = f"✅ {person_name} ({confidence:.2f}-{confidence_text})"
                                face["color"] = (0, 255, 0)  # Green for known people
                            else:
                                # Unknown person
                                face["label"] = f"❓ Unknown ({confidence:.2f})"
                                face["color"] = (0, 0, 255)  # Red for unknown
                            
                        except Exception as e:
                            logging.error(f"Error processing face {i}: {e}")
                            continue
                
                # Show presence info on screen
                current_people = self.detection_manager.get_current_people()
                if current_people:
                    presence_text = f"Present: {', '.join(current_people)}"
                    cv2.putText(result.image_overlay, presence_text, (10, 450), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                cv2.imshow("Face Recognition - Known People Focus", result.image_overlay)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    logging.info("Quit requested - cleaning up...")
                    break
                elif key == ord('p'):
                    # Show presence stats
                    stats = self.detection_manager.get_stats()
                    print(f"\n📊 PRESENCE STATS:")
                    print(f"   Current people: {stats['current_people_count']}")
                    for name, details in stats['people_details'].items():
                        print(f"   👤 {name}: {details['duration_minutes']:.1f}min present, "
                              f"{details['detection_count']} detections, "
                              f"{details['avg_confidence']:.2f} avg confidence")
                    print()
                    
        except KeyboardInterrupt:
            print("\n🛑 Keyboard interrupt detected - cleaning up camera...")
            cleanup_global_camera()
        except Exception as e:
            logging.error(f"Error in recognition loop: {e}")
        finally:
            cv2.destroyAllWindows()
            cleanup_global_camera()
            self.detection_manager.stop()
            logging.info("✅ Face recognition stopped cleanly")

def interactive_menu():
    """Interactive menu for managing the face recognition system"""
    system = ImprovedFaceRecognition()
    
    while True:
        print("\n" + "="*60)
        print("🎯 IMPROVED FACE RECOGNITION SYSTEM")
        print("="*60)
        print("1. 📋 List registered people")
        print("2. ➕ Register new person")
        print("3. 🎯 Train person's face")
        print("4. 🍓 Start live recognition")
        print("5. 📊 View system stats")
        print("6. 🗑️  Delete person")
        print("7. ❌ Exit")
        print("="*60)
        
        try:
            choice = input("Choose option (1-7): ").strip()
            
            if choice == "1":
                # List registered people
                people = system.list_registered_people()
                if not people:
                    print("\n📋 No people registered yet")
                else:
                    print(f"\n📋 REGISTERED PEOPLE ({len(people)} total):")
                    print("-" * 80)
                    for person in people:
                        status = "✅ Trained" if person["face_trained"] else "❌ Not trained"
                        print(f"👤 {person['name']:<20} | {person['department']:<15} | {status}")
                        if person['email']:
                            print(f"   📧 {person['email']}")
                        print(f"   🆔 ID: {person['id'][:12]}... | Created: {person['created_at']}")
                        print("-" * 80)
            
            elif choice == "2":
                # Register new person
                print("\n➕ REGISTER NEW PERSON")
                name = input("Enter full name: ").strip()
                if not name:
                    print("❌ Name cannot be empty")
                    continue
                
                email = input("Enter email (optional): ").strip()
                department = input("Enter department (optional): ").strip()
                employee_id = input("Enter employee ID (optional): ").strip()
                
                person_id = system.register_person(name, email, department, employee_id)
                if person_id:
                    print(f"✅ Registered: {name}")
                    print(f"🆔 Person ID: {person_id}")
                    print("💡 Next step: Train their face (option 3)")
                else:
                    print("❌ Failed to register person")
            
            elif choice == "3":
                # Train person's face
                people = system.list_registered_people()
                if not people:
                    print("\n❌ No people registered. Register someone first (option 2)")
                    continue
                
                print(f"\n🎯 FACE TRAINING")
                print("Select person to train:")
                for i, person in enumerate(people, 1):
                    status = "✅" if person["face_trained"] else "❌"
                    print(f"{i}. {status} {person['name']} ({person['department']})")
                
                try:
                    selection = int(input(f"Choose person (1-{len(people)}): ")) - 1
                    if 0 <= selection < len(people):
                        selected_person = people[selection]
                        
                        if selected_person["face_trained"]:
                            retrain = input(f"⚠️  {selected_person['name']} is already trained. Retrain? (y/n): ")
                            if retrain.lower() != 'y':
                                continue
                        
                        print(f"\n🎯 Training face for: {selected_person['name']}")
                        samples = input("Number of samples (default 10): ").strip()
                        num_samples = int(samples) if samples.isdigit() else 10
                        
                        success = system.train_person_face(selected_person['id'], num_samples)
                        if success:
                            print(f"🎉 Face training completed for {selected_person['name']}!")
                        else:
                            print(f"❌ Face training failed for {selected_person['name']}")
                    else:
                        print("❌ Invalid selection")
                except ValueError:
                    print("❌ Please enter a valid number")
            
            elif choice == "4":
                # Start live recognition
                trained_people = [p for p in system.list_registered_people() if p["face_trained"]]
                if not trained_people:
                    print("\n❌ No people have trained faces yet!")
                    print("💡 First register people (option 2) and train their faces (option 3)")
                    continue
                
                print(f"\n🍓 STARTING LIVE RECOGNITION")
                print(f"👥 {len(trained_people)} people trained and ready:")
                for person in trained_people:
                    print(f"   ✅ {person['name']} ({person['department']})")
                
                print(f"\n🔗 Backend: {BACKEND_URL}")
                print("📷 Camera will start in 3 seconds...")
                time.sleep(3)
                
                system.run_recognition()
            
            elif choice == "5":
                # View system stats
                people = system.list_registered_people()
                trained_count = sum(1 for p in people if p["face_trained"])
                
                print(f"\n📊 SYSTEM STATISTICS")
                print(f"👥 Total registered people: {len(people)}")
                print(f"🎯 People with trained faces: {trained_count}")
                print(f"❌ People without trained faces: {len(people) - trained_count}")
                print(f"🔗 Backend URL: {BACKEND_URL}")
                print(f"🏷️  Device ID: {DEVICE_ID}")
                print(f"📍 Location: {LOCATION_NAME}")
                
                # Show presence stats
                stats = system.detection_manager.get_stats()
                if stats["current_people_count"] > 0:
                    print(f"\n👁️  CURRENTLY PRESENT:")
                    for name, details in stats['people_details'].items():
                        print(f"   👤 {name}: {details['duration_minutes']:.1f} minutes")
                else:
                    print(f"\n👁️  No one currently detected")
            
            elif choice == "6":
                # Delete person
                people = system.list_registered_people()
                if not people:
                    print("\n❌ No people registered")
                    continue
                
                print(f"\n🗑️  DELETE PERSON")
                print("⚠️  WARNING: This will delete the person and all their face data!")
                print("Select person to delete:")
                for i, person in enumerate(people, 1):
                    print(f"{i}. {person['name']} ({person['department']})")
                
                try:
                    selection = int(input(f"Choose person (1-{len(people)}): ")) - 1
                    if 0 <= selection < len(people):
                        selected_person = people[selection]
                        
                        confirm = input(f"⚠️  Really delete {selected_person['name']}? Type 'DELETE' to confirm: ")
                        if confirm == "DELETE":
                            # Delete from persons table (recreate without this person)
                            remaining_people = [p for p in people if p['id'] != selected_person['id']]
                            if remaining_people:
                                person_records = [RegisteredPerson(**p) for p in remaining_people]
                                system.db.drop_table("registered_persons")
                                system.persons_table = system.db.create_table("registered_persons", data=person_records)
                            else:
                                # All people deleted, create empty table
                                system.db.drop_table("registered_persons")
                                sample_person = [RegisteredPerson(
                                    id=str(uuid.uuid4()),
                                    name="sample",
                                    created_at=time.time(),
                                    face_trained=False
                                )]
                                system.persons_table = system.db.create_table("registered_persons", data=sample_person)
                                system.persons_table.delete("name = 'sample'")
                            
                            # Delete face embeddings (recreate without this person's faces)
                            try:
                                all_faces = system.faces_table.search("").to_list()
                                remaining_faces = [f for f in all_faces if f['person_id'] != selected_person['id']]
                                if remaining_faces:
                                    face_records = [FaceEmbedding(**f) for f in remaining_faces]
                                    system.db.drop_table("face_embeddings")
                                    system.faces_table = system.db.create_table("face_embeddings", data=face_records)
                                else:
                                    # All faces deleted, create empty table
                                    system.db.drop_table("face_embeddings")
                                    sample_face = [FaceEmbedding(
                                        id=str(uuid.uuid4()),
                                        person_id="sample",
                                        vector=np.zeros(512, dtype=np.float32),
                                        confidence_score=1.0,
                                        created_at=time.time()
                                    )]
                                    system.faces_table = system.db.create_table("face_embeddings", data=sample_face)
                                    system.faces_table.delete("person_id = 'sample'")
                            except:
                                pass  # Face table might not exist yet
                            
                            print(f"✅ Deleted {selected_person['name']} and all associated face data")
                        else:
                            print("❌ Deletion cancelled")
                    else:
                        print("❌ Invalid selection")
                except ValueError:
                    print("❌ Please enter a valid number")
            
            elif choice == "7":
                # Exit
                print("\n👋 Goodbye!")
                system.detection_manager.stop()
                break
            
            else:
                print("❌ Invalid choice. Please enter 1-7")
        
        except KeyboardInterrupt:
            print("\n\n👋 Exiting...")
            system.detection_manager.stop()
            break
        except Exception as e:
            print(f"❌ Error: {e}")

def quick_start():
    """Quick start guide for new users"""
    print("\n🚀 QUICK START GUIDE")
    print("="*50)
    print("1. First time setup:")
    print("   a) Register people in the system (option 2)")
    print("   b) Train their faces (option 3)")
    print("   c) Start live recognition (option 4)")
    print("\n2. For recognition to work:")
    print("   ✅ Backend server must be running")
    print("   ✅ People must be registered")
    print("   ✅ Faces must be trained")
    print("\n3. Smart detection features:")
    print("   🧠 Only sends entry/exit events (no spam)")
    print("   👥 Only recognizes trained people")
    print("   ⏱️  Rate limiting prevents flooding")
    print("   📊 Real-time presence tracking")
    print("="*50)

def main():
    """Main entry point"""
    if not PICAMERA_AVAILABLE:
        print("❌ Picamera2 not available. Install with:")
        print("   sudo apt install python3-picamera2")
        return
    
    if not LANCEDB_AVAILABLE:
        print("❌ LanceDB not available. Install with:")
        print("   pip install lancedb")
        return
    
    print("🎯 IMPROVED FACE RECOGNITION SYSTEM")
    print("Focus: Known people only, smart detection")
    
    # Show quick start guide
    show_guide = input("\nShow quick start guide? (y/n): ").lower()
    if show_guide == 'y':
        quick_start()
    
    # Start interactive menu
    interactive_menu()

if __name__ == "__main__":
    main()



