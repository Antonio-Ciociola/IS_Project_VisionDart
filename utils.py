import numpy as np
import math
import cv2
from ultralytics import YOLO
from PIL import Image

# def line_intersection(p1, p2, p3, p4):
# 	# Compute intersection of line (p1, p2) and (p3, p4)
# 	x1, y1 = p1
# 	x2, y2 = p2
# 	x3, y3 = p3
# 	x4, y4 = p4

# 	denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
# 	if denom == 0:
# 		return None  # Lines are parallel

# 	px = ((x1*y2 - y1*x2)*(x3 - x4) - (x1 - x2)*(x3*y4 - y3*x4)) / denom
# 	py = ((x1*y2 - y1*x2)*(y3 - y4) - (y1 - y2)*(x3*y4 - y3*x4)) / denom
# 	return [px, py]


def line_intersection(p1, p2, q1, q2):
    """Returns the intersection point of lines p1-p2 and q1-q2, or None if no segment intersection."""

    def det(a, b):
        return a[0] * b[1] - a[1] * b[0]

    r = np.array(p2) - np.array(p1)
    s = np.array(q2) - np.array(q1)
    denom = det(r, s)
    if denom == 0:
        return None  # Parallel or colinear
    u = det((np.array(q1) - np.array(p1)), r) / denom
    t = det((np.array(q1) - np.array(p1)), s) / denom
    if 0 <= u <= 1 and t >= 0:
        intersection = p1 + t * r
        return intersection
    return None


def distance_to_polygon(center, point, polygon):
    """Return distance from center to polygon along the line toward point."""
    center = np.array(center, dtype=np.float32)
    point = np.array(point, dtype=np.float32)
    direction = point - center
    min_dist = None
    for i in range(len(polygon)):
        p1 = np.array(polygon[i])
        p2 = np.array(polygon[(i + 1) % len(polygon)])
        # print(center)
        intersect = line_intersection(center, center + direction, p1, p2)
        if intersect is not None:
            dist = np.linalg.norm(intersect - center)
            if min_dist is None or dist < min_dist:
                min_dist = dist
    return min_dist


def get_dart_score(dart, center, board, cardinals):

    score_sectors = [
        20,
        1,
        18,
        4,
        13,
        6,
        10,
        15,
        2,
        17,
        3,
        19,
        7,
        16,
        8,
        11,
        14,
        9,
        12,
        5,
    ]
    radii = [6.35, 16, 99, 107, 162, 170]
    radii = [r / radii[-1] for r in radii]

    x, y = dart

    segment = distance_to_polygon(center, dart, board)

    distance_from_center = np.linalg.norm(np.array(center) - np.array(dart))

    if center != dart and segment is not None:
        percentage = distance_from_center / segment
    else:
        percentage = 0

    if(len(cardinals) != 4):
        # print("Missing cardinals, expected 4, got", len(cardinals))
        return 0

    north = cardinals[0]
    south = cardinals[1]
    west = cardinals[2]
    east = cardinals[3]

    directions = [north, east, south, west]

    angles = []
    for pt in directions:
        dx = pt[0] - center[0]
        dy = pt[1] - center[1]
        angle = np.arctan2(dy, dx)
        if angle < 0:
            angle += 2 * np.pi
        angles.append(angle)

    shift = 0

    while angles[0] > angles[-1]:
        shift += 1
        angles = angles[1:] + angles[:1]

    angles = sorted(angles)

    angles.append(angles[0] + 2 * np.pi)

    angle = math.atan2(
        y - center[1], x - center[0]
    )  # start at the left end of the 6 point sector

    # print(angle, angles)
    if angle < 0:
        angle += 2 * math.pi

    if angle < angles[0]:
        angle = angle + 2 * np.pi

    for i in range(4):
        if angles[i] <= angle < angles[(i + 1)]:
            last = i
            break

    # last = last
    angles = angles[last:] + angles[:last]

    last += shift

    sector = None
    # for i in range(4):

    angle -= angles[0]  # start at the left end of the 6 point sector

    sector = 3
    if angles[1] > angles[0]:
        step = (angles[1] - angles[0]) / 5
    else:
        step = (angles[1] + 2 * np.pi - angles[0]) / 5

    for j in range(5):
        angle -= step

        if angle <= 0:
            sector = last * 5 + j
            break

    sector = sector % 20
    # print(sector)

    # sector = None
    # sector_angle = 2 * math.pi / len(score_sectors)
    # for i in range(len(score_sectors)):
    #     start_angle = i * sector_angle
    #     end_angle = (i + 1) * sector_angle
    #     if start_angle <= angle < end_angle:
    #         sector = i
    #         break
    # if sector is None:
    #     sector = 0  # fallback

    # sector = int(angle / (2 * math.pi) * len(score_sectors))

    # print("Dart is outside the board")
    base_score = score_sectors[sector]
    # base_score = sector
    if percentage <= radii[0]:
        score = 50
    elif percentage <= radii[1]:
        score = 25
    elif radii[2] <= percentage <= radii[3]:
        score = base_score * 3
    elif radii[4] <= percentage <= radii[5]:
        score = base_score * 2
    elif percentage > radii[5]:
        score = 0
    else:
        score = base_score
    return score


def shrink_polygon(polygon, factor, center):
    """Shrink a polygon by a factor towards its center."""
    center = np.array(center, dtype=np.float32)
    new_polygon = []
    for point in polygon:
        point = np.array(point, dtype=np.float32)
        direction = point - center
        new_point = center + direction * factor
        new_polygon.append(new_point.tolist())
    return new_polygon


def ellipse_from_4_points(points):
    # Order assumed: North, South, West, East
    dst_pts = np.array(points, dtype=np.float32)

    # Canonical square points (e.g., forming a unit square centered at origin)
    src_pts = np.array(
        [[0, -1], [0, 1], [-1, 0], [1, 0]],  # North  # South  # West  # East
        dtype=np.float32,
    )

    # Compute homography from canonical square to distorted quadrilateral
    H, _ = cv2.findHomography(src_pts, dst_pts)

    # Create circle points in canonical space
    theta = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    circle = np.vstack(
        (np.cos(theta), np.sin(theta), np.ones_like(theta))
    )  # homogeneous coords

    # Apply homography
    ellipse = H @ circle
    ellipse /= ellipse[2]  # Normalize

    # Convert to (x, y) list
    ellipse_points = list(zip(ellipse[0], ellipse[1]))
    ellipse_points.append(ellipse_points[0])
    return ellipse_points

def get_img_and_labels(id):
    path_image = f"./dataset/images_raw/{id}.jpg"
    path_det = f"./dataset/labels_raw/{id}.txt"
    path_seg = f"./dataset/seglabels_raw/{id}.txt"

    with open(path_det, 'r') as f:
        det = f.readlines()
    with open(path_seg, 'r') as f:
        seg = f.readlines()
    
    img = Image.open(path_image)

    cardinals=[]
    darts=[]
    center=None
    board=[]

    for line in det:
        parts = line.strip().split()
        cls = int(parts[0])
        pos = parts[1:3]
        pos = [float(coord) for coord in pos]
        if cls in range(0, 4):
            cardinals.append([pos,cls])
        elif cls == 4:
            darts.append(pos)
        elif cls == 5:
            center = pos

    cardinals = sorted(cardinals, key=lambda x: x[1])
    cardinals = [c[0] for c in cardinals]

    # print(f"Image: {id}, Detected {len(cardinals)} cardinals, {len(darts)} darts, {len(center)} centers")

    assert len (seg) == 1, f"Expected one segmentation line for {id}, got {len(seg)}"
    seg = seg[0].strip().split(' ')[1:]
    board = [[float(x), float(y)] for x, y in zip(seg[0::2], seg[1::2])]

    return img, cardinals, darts, center, board


def get_img_scores(id):
    _, cardinals, darts, center, board = get_img_and_labels(id)

    scores = []
    for dart in darts:
        score = get_dart_score(dart, center, board, cardinals)
        scores.append(score)
    return scores, (cardinals, darts, center, board)


def ellipse_from_segmentation(segmentation):
    # Convert to NumPy array of float32
    board_np = np.array(segmentation, dtype=np.float32)

    # Reshape if necessary: ensure shape (N, 1, 2) for OpenCV
    if board_np.ndim == 2 and board_np.shape[1] == 2:
        board_np = board_np.reshape((-1, 1, 2))
    assert len(board_np), "Segmentation must contain at least one point"

    # Fit an ellipse
    ellipse = cv2.fitEllipse(board_np)
    center, axes, angle = ellipse

    # Generate points on the ellipse
    ellipse_points = []
    angle_rad = np.deg2rad(angle)  # Convert rotation angle to radians
    a, b = axes[0] / 2, axes[1] / 2  # Axes are diameter, convert to radius

    for i in range(40):
        theta = 2 * np.pi * i / 40
        x = a * np.cos(theta)
        y = b * np.sin(theta)

        # Apply rotation
        x_rot = x * np.cos(angle_rad) - y * np.sin(angle_rad)
        y_rot = x * np.sin(angle_rad) + y * np.cos(angle_rad)

        # Translate to center
        ellipse_points.append((center[0] + x_rot, center[1] + y_rot))

    ellipse_points.append(ellipse_points[0])  # Close the loop
    return ellipse_points

model_det = None
model_seg = None
model_det_path = None
model_seg_path = None

def infer(image_path, det_model, seg_model=None,ellipse=True):

    global model_det, model_seg, model_det_path, model_seg_path
    if model_det is None or model_det_path != det_model:
        model_det = YOLO(det_model)
        model_det_path = det_model
    results_det = model_det.predict(image_path,verbose=False)


    detected_darts = []
    detected_points = []
    detected_center = None

    for box in results_det[0].boxes:
        cls = (
            int(box.cls[0].item())
            if hasattr(box, "cls")
            else int(box.data[0, 5].item())
        )
        cx, cy, _, _ = box.xywhn[0].tolist()
        if cls == 4:
            detected_darts.append((cx, cy))
        elif cls == 5:
            detected_center = (cx, cy)
        else:
            detected_points.append((cx, cy, cls))

    # Sort detected_points by cls (the third element in each tuple)
    detected_points.sort(key=lambda x: x[2])
    # Remove the class index from detected_points, keep only (x, y)
    detected_points = [(x, y) for x, y, _ in detected_points]


    if seg_model is not None:

        if model_seg is None or model_seg_path != seg_model:
            model_seg = YOLO(seg_model)
            model_seg_path = seg_model

        results_seg = model_seg.predict(image_path,verbose=False)
        detected_board = [tuple(map(float, pt)) for pt in results_seg[0].masks.xyn[0]]
        if ellipse:
            # Fit an ellipse to the detected board points
            detected_board = ellipse_from_segmentation(detected_board)
    else:
        if len(detected_points) !=4:
            return detected_points, detected_darts, detected_center, None
        detected_board = ellipse_from_4_points(detected_points[:4])

    return detected_points, detected_darts, detected_center, detected_board



def infer_and_score(image_path, det_model, seg_model=None, ellipse=True):
    detected_points, detected_darts, detected_center, detected_board = infer(
        image_path, det_model, seg_model, ellipse
    )

    if detected_board is None:
        return [], (detected_points, detected_darts, detected_center, detected_board)

    if detected_center is None:
        return [], (detected_points, detected_darts, detected_center, detected_board)

    scores = []
    for dart in detected_darts:
        score = get_dart_score(dart, detected_center, detected_board, detected_points)
        scores.append(score)

    return scores, (detected_points, detected_darts, detected_center, detected_board)


def rotate_points(points, angle, center):
    """Rotate points around a center by a given angle in degrees."""
    rotated_points = []
    angle = np.deg2rad(angle)  # Convert angle to radians
    for point in points:
        x, y = point
        cx, cy = center
        x_rot = cx + (x - cx) * np.cos(angle) - (y - cy) * np.sin(angle)
        y_rot = cy + (x - cx) * np.sin(angle) + (y - cy) * np.cos(angle)
        rotated_points.append((x_rot, y_rot))
    return rotated_points