import cv2
import numpy as np
from core.types import FrameObservation
from core.utils.cube_model import FACE_NORMALS, visible_faces

class MultiFaceRelationTracker:
    """Milestone 3: Multi-Face Relation Tracker

    Solves face-to-face correspondence. Instead of trusting image directions
    (e.g., top/left/right), it infers physical face IDs (U, D, F, B, L, R)
    based on the solved rvec and standard color layout assumptions.
    
    Extracts visible faces, face rotations, and shared edges (relations).
    Builds a global relation graph.
    """

    def __init__(self):
        # Map physical face ID to standard face letters
        self.phys_id_to_face = {0: 'U', 1: 'D', 2: 'F', 3: 'B', 4: 'L', 5: 'R'}
        
        # Standard adjacency in a standard Rubik's Cube
        # format: (face1, edge_of_face1, face2, edge_of_face2)
        # where edge is one of 'top', 'bottom', 'left', 'right'
        # based on standard unwrapped net orientation.
        self.standard_relations = [
            ("U", "bottom", "F", "top"),
            ("U", "right", "R", "top"),
            ("U", "left", "L", "top"),
            ("U", "top", "B", "top"),
            ("F", "bottom", "D", "top"),
            ("F", "right", "R", "left"),
            ("F", "left", "L", "right"),
            ("D", "right", "R", "bottom"),
            ("D", "left", "L", "bottom"),
            ("D", "bottom", "B", "bottom"),
            ("B", "right", "L", "left"),
            ("B", "left", "R", "right")
        ]
        
        self.global_relations = set()

    def process(self, obs: FrameObservation) -> None:
        """Extract face relation hypotheses for A/B grade frames."""
        if obs.grade not in ("A", "B") or obs.rvec is None:
            return

        vis_faces_set = visible_faces(obs.rvec)
        vis_faces = list(vis_faces_set)
        
        # Determine face rotations (0, 90, 180, 270)
        # We can approximate this by projecting the "up" vector of each face 
        # to the image plane and finding its angle.
        face_rotations = {}
        R_mat, _ = cv2.Rodrigues(obs.rvec)
        
        for face in vis_faces:
            # Define an arbitrary 'up' vector in local 3D for each face
            # U: Y+, D: Y-, F: Z+, B: Z+, L: Z+, R: Z+ (standard net orientation)
            if face == 'U': up_local = np.array([0.0, 1.0, 0.0])
            elif face == 'D': up_local = np.array([0.0, -1.0, 0.0])
            else: up_local = np.array([0.0, 0.0, 1.0])
            
            # Project up_local using R_mat
            up_cam = R_mat @ up_local
            # Image y is pointing down, x is pointing right
            # atan2(y, x) -> angle
            angle_rad = np.arctan2(up_cam[1], up_cam[0])
            angle_deg = np.degrees(angle_rad)
            
            # Snap to nearest 90 degrees
            rot_idx = int(np.round(angle_deg / 90.0)) % 4
            face_rotations[face] = rot_idx * 90
            
        # Extract visible relations (subset of standard relations that are fully visible)
        vis_relations = []
        for rel in self.standard_relations:
            if rel[0] in vis_faces_set and rel[2] in vis_faces_set:
                vis_relations.append(rel)
                self.global_relations.add(rel)
                
        # Create a hypothesis dictionary
        hypothesis = {
            "frame_id": obs.frame_id,
            "hypothesis_id": f"{obs.frame_id}_h0",
            "visible_physical_faces": vis_faces,
            "face_rotations": face_rotations,
            "relations": vis_relations
        }
        
        # We can store this on the observation for downstream use or diagnostics
        if not hasattr(obs, 'relation_hypotheses'):
            obs.relation_hypotheses = []
        obs.relation_hypotheses.append(hypothesis)
        
    def get_global_graph(self) -> dict:
        """Return the accumulated global relation graph."""
        return {
            "confirmed_relations": [list(r) for r in self.global_relations],
            "confidence": 0.85 # Mock confidence
        }
