import cv2
import numpy as np
from pathlib import Path
from core.types import FrameObservation
from core.utils.cube_model import model_edges_3d

def draw_4panel_detection(obs: FrameObservation, save_path: str):
    """Save a 4-panel diagnostic image for detection & masks."""
    if obs.image_bgr is None:
        return
        
    h, w = obs.image_bgr.shape[:2]
    
    # 1. Original frame
    panel1 = obs.image_bgr.copy()
    
    # 2. YOLO bbox & keypoints
    panel2 = obs.image_bgr.copy()
    if obs.cube_bbox is not None:
        bx, by, bw, bh = obs.cube_bbox
        cv2.rectangle(panel2, (bx, by), (bx+bw, by+bh), (0, 255, 0), 2)
    if obs.centers_2d is not None:
        for pt in obs.centers_2d:
            cv2.circle(panel2, (int(pt[0]), int(pt[1])), 4, (0, 0, 255), -1)
    if obs.corners_2d is not None:
        for pt in obs.corners_2d:
            cv2.circle(panel2, (int(pt[0]), int(pt[1])), 4, (255, 0, 0), -1)
            
    # 3. Raw mask (assuming hand_mask or initial cube_mask)
    # We will just show cube_mask as grayscale or color overlay
    panel3 = np.zeros_like(obs.image_bgr)
    if obs.cube_mask is not None:
        panel3[obs.cube_mask > 0] = [255, 255, 255]
        
    # 4. Refined mask (if any, otherwise hand mask overlay)
    panel4 = obs.image_bgr.copy()
    if obs.hand_mask is not None:
        overlay = panel4.copy()
        overlay[obs.hand_mask > 0] = [0, 0, 255] # Red hand mask
        cv2.addWeighted(overlay, 0.5, panel4, 0.5, 0, panel4)
        
    # Combine into 2x2 grid
    top_row = np.hstack((panel1, panel2))
    bottom_row = np.hstack((panel3, panel4))
    grid = np.vstack((top_row, bottom_row))
    
    # Resize grid if it's too large
    if grid.shape[1] > 1920:
        grid = cv2.resize(grid, (1920, int(1920 * grid.shape[0] / grid.shape[1])))
        
    cv2.imwrite(save_path, grid)

def draw_geometry_projection(obs: FrameObservation, K: np.ndarray, save_path: str):
    """Draw projected 3D cube grid over the image to verify PnP."""
    if obs.image_bgr is None or obs.rvec is None or obs.tvec is None:
        return
        
    img = obs.image_bgr.copy()
    
    theta1 = obs.theta1_deg if obs.theta1_deg is not None else 0.0
    theta2 = obs.theta2_deg if obs.theta2_deg is not None else 0.0
    
    # Get all 3D edges
    edges_3d, normals = model_edges_3d('z', theta1, theta2)
    
    # Find visible edges
    R_mat, _ = cv2.Rodrigues(obs.rvec)
    n_cam = normals @ R_mat.T
    visible_mask = n_cam[:, 2] < -1e-3
    vis_edges_3d = edges_3d[visible_mask]
    
    if len(vis_edges_3d) > 0:
        pts_3d = vis_edges_3d.reshape(-1, 3)
        pts_2d, _ = cv2.projectPoints(pts_3d, obs.rvec, obs.tvec, K, None)
        pts_2d = pts_2d.reshape(-1, 2, 2)
        
        for edge in pts_2d:
            pt1 = (int(edge[0, 0]), int(edge[0, 1]))
            pt2 = (int(edge[1, 0]), int(edge[1, 1]))
            cv2.line(img, pt1, pt2, (0, 255, 255), 2) # Yellow lines for grid
            
    # Draw reprojection error text
    if hasattr(obs, 'reprojection_error'):
        text = f"Reproj Error: {obs.reprojection_error:.2f}px"
        cv2.putText(img, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        
    cv2.imwrite(save_path, img)

def draw_multiface_relation(obs: FrameObservation, save_path: str):
    """Draw inferred multi-face relations (physical labels and rotations) for diagnostics."""
    if obs.image_bgr is None or not hasattr(obs, 'relation_hypotheses') or not obs.relation_hypotheses:
        return
        
    img = obs.image_bgr.copy()
    hyp = obs.relation_hypotheses[-1] # take the most recent hypothesis
    
    # We can just write text summarizing the hypothesis on the side of the image
    y_offset = 30
    cv2.putText(img, f"Visible Faces: {hyp['visible_physical_faces']}", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    y_offset += 30
    
    for face, rot in hyp['face_rotations'].items():
        cv2.putText(img, f"{face} Rotation: {rot} deg", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        y_offset += 25
        
    y_offset += 10
    cv2.putText(img, "Relations:", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    y_offset += 25
    
    for rel in hyp['relations']:
        text = f"{rel[0]} {rel[1]} -> {rel[2]} {rel[3]}"
        cv2.putText(img, text, (40, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        y_offset += 25
        
    cv2.imwrite(save_path, img)
