# High-Contrast Universal Everyday Object Vocabulary & Semantic Mapping

CATEGORY_MAP = {
    # People
    "person": "People",

    # Electronics & Gadgets
    "cell phone": "Electronics",
    "smartphone": "Electronics",
    "laptop": "Electronics",
    "tablet": "Electronics",
    "smartwatch": "Electronics",
    "headphones": "Electronics",
    "earbuds": "Electronics",
    "charger": "Electronics",
    "charging cable": "Electronics",
    "power bank": "Electronics",
    "tv": "Electronics",
    "monitor": "Electronics",
    "remote": "Electronics",
    "keyboard": "Electronics",
    "mouse": "Electronics",
    "speaker": "Electronics",
    "camera": "Electronics",
    "calculator": "Electronics",

    # Personal Accessories & Wearables
    "eyeglasses": "Personal Accessories",
    "sunglasses": "Personal Accessories",
    "wristwatch": "Personal Accessories",
    "wallet": "Personal Accessories",
    "leather wallet": "Personal Accessories",
    "money bag": "Personal Accessories",
    "purse": "Personal Accessories",
    "keys": "Personal Accessories",
    "id card": "Personal Accessories",
    "ring": "Personal Accessories",
    "backpack": "Personal Accessories",
    "handbag": "Personal Accessories",
    "suitcase": "Personal Accessories",
    "umbrella": "Personal Accessories",
    "hat": "Personal Accessories",
    "helmet": "Personal Accessories",
    "shoe": "Personal Accessories",

    # Stationery & Office
    "book": "Stationery & Office",
    "notebook": "Stationery & Office",
    "pen": "Stationery & Office",
    "scissors": "Stationery & Office",

    # Drinkware & Kitchen
    "bottle": "Drinkware & Kitchen",
    "cup": "Drinkware & Kitchen",
    "coffee mug": "Drinkware & Kitchen",
    "bowl": "Drinkware & Kitchen",
    "plate": "Drinkware & Kitchen",
    "spoon": "Drinkware & Kitchen",
    "knife": "Drinkware & Kitchen",

    # Food & Groceries
    "banana": "Food & Produce",
    "apple": "Food & Produce",
    "sandwich": "Food & Produce",
    "orange": "Food & Produce",
    "pizza": "Food & Produce",
    "burger": "Food & Produce",
    "cake": "Food & Produce",

    # Home, Furniture & Appliances
    "chair": "Furniture & Home",
    "couch": "Furniture & Home",
    "bed": "Furniture & Home",
    "table": "Furniture & Home",
    "pillow": "Furniture & Home",
    "lamp": "Furniture & Home",
    "ceiling fan": "Appliances",
    "microwave": "Appliances",
    "refrigerator": "Appliances",
    "clock": "Furniture & Home",
    "mirror": "Furniture & Home",
    "potted plant": "Furniture & Home",
    "box": "Furniture & Home",
    "door": "Furniture & Home",

    # Health & Tools
    "toothbrush": "Health & Care",
    "perfume bottle": "Health & Care",
    "hammer": "Tools & Utility",
    "screwdriver": "Tools & Utility",

    # Vehicles & Animals
    "bicycle": "Vehicles",
    "car": "Vehicles",
    "motorcycle": "Vehicles",
    "bus": "Vehicles",
    "truck": "Vehicles",
    "cat": "Animals",
    "dog": "Animals",
    "bird": "Animals",
}

# Focused 48 high-contrast everyday prompts for YOLO-World (removes overlapping noise classes)
UNIVERSAL_VOCABULARY = [
    "person",
    "smartphone",
    "laptop",
    "keyboard",
    "mouse",
    "monitor",
    "headphones",
    "earbuds",
    "charger",
    "power bank",
    "smartwatch",
    "camera",
    "speaker",
    "leather wallet",
    "money bag",
    "purse",
    "eyeglasses",
    "sunglasses",
    "wristwatch",
    "keys",
    "backpack",
    "handbag",
    "umbrella",
    "hat",
    "helmet",
    "shoe",
    "book",
    "notebook",
    "pen",
    "scissors",
    "bottle",
    "cup",
    "coffee mug",
    "bowl",
    "chair",
    "couch",
    "bed",
    "table",
    "pillow",
    "lamp",
    "ceiling fan",
    "clock",
    "potted plant",
    "car",
    "motorcycle",
    "bicycle",
    "cat",
    "dog",
]

CATEGORY_COLORS_BGR = {
    "Electronics": (246, 130, 59),
    "People": (129, 185, 16),
    "Drinkware & Kitchen": (11, 158, 245),
    "Personal Accessories": (246, 92, 139),
    "Stationery & Office": (212, 182, 6),
    "Furniture & Home": (153, 102, 236),
    "Appliances": (235, 99, 99),
    "Health & Care": (180, 130, 250),
    "Tools & Utility": (95, 175, 220),
    "Vehicles": (68, 68, 239),
    "Food & Produce": (22, 197, 132),
    "Animals": (110, 190, 52),
}

DEFAULT_COLOR_BGR = (210, 214, 220)


def get_category(class_name: str) -> str:
    clean = class_name.strip().lower()
    if clean in CATEGORY_MAP:
        return CATEGORY_MAP[clean]
    if any(w in clean for w in ("phone", "laptop", "cable", "charger", "watch", "ear", "headphone", "cam", "usb", "mic")):
        return "Electronics"
    if any(w in clean for w in ("glass", "ring", "bag", "shoe", "wallet", "purse", "key", "card", "cap", "hat")):
        return "Personal Accessories"
    if any(w in clean for w in ("pen", "book", "paper", "note", "file")):
        return "Stationery & Office"
    if any(w in clean for w in ("bottle", "cup", "mug", "plate", "bowl", "food", "fruit")):
        return "Drinkware & Kitchen"
    return "Custom / General"


def get_category_color(category: str) -> tuple:
    return CATEGORY_COLORS_BGR.get(category, DEFAULT_COLOR_BGR)


def infer_scene_context(class_counts: dict, interactions: list = None) -> tuple:
    if not class_counts:
        return "Standby / Scanning", "Scanning live feed — no objects detected in view yet."

    keys = set(k.lower() for k in class_counts.keys())
    people_cnt = class_counts.get("person", 0)

    if {"laptop", "keyboard", "mouse", "monitor", "table"} & keys:
        badge = "Workstation / Desk Environment"
    elif {"cell phone", "smartphone", "headphones", "earbuds", "smartwatch"} & keys and people_cnt >= 1:
        badge = "Mobile & Personal Tech Active"
    elif {"car", "bus", "truck", "motorcycle", "bicycle"} & keys:
        badge = "Traffic & Street Mobility"
    elif {"cup", "coffee mug", "bottle", "bowl", "plate", "pizza", "sandwich"} & keys:
        badge = "Dining / Refreshment Zone"
    elif {"couch", "bed", "tv", "potted plant", "pillow"} & keys:
        badge = "Indoor Living Space"
    elif people_cnt >= 3:
        badge = f"Multi-Person Crowd ({people_cnt} People)"
    elif people_cnt >= 1:
        badge = "Single Subject Monitoring"
    else:
        badge = "Multi-Object Tabletop / Room"

    sorted_objs = sorted(class_counts.items(), key=lambda kv: kv[1], reverse=True)
    top_parts = [f"{cnt} {name.title()}{'s' if cnt > 1 and not name.endswith('s') else ''}" for name, cnt in sorted_objs[:5]]
    obj_summary = ", ".join(top_parts)
    if len(sorted_objs) > 5:
        obj_summary += f" (+{len(sorted_objs) - 5} more)"

    if interactions:
        act_str = " · ".join(interactions[:3])
        narrator = f"Detected {obj_summary} — Active: {act_str}."
    else:
        narrator = f"Live View contains {obj_summary}."

    return badge, narrator