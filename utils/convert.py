import numpy as np

def track_to_list(boxes_tensor, ids_tensor):
    """Convert từ return của .track(): boxes.xyxy và boxes.id"""
    if boxes_tensor is None or ids_tensor is None:
        return []

    if len((boxes_tensor)) == 0 :
        return []

    boxes = boxes_tensor.detach().cpu().numpy()
    ids = ids_tensor.detach().cpu().numpy().astype(int)

    result = []
    for box, track_id in zip(boxes, ids):
        x, y, w, h = box

        x1 = int(x - w/2)
        y1 = int(y - h/2)
        x2 = int(x + w/2)
        y2 = int(y + h/2)

        result.append({
            "id": int(track_id),
            "bbox": [x1, y1, x2, y2]
        })

    return result