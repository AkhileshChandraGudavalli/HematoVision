import xml.etree.ElementTree as ET
import os
from pathlib import Path

CLASS_MAP = {'RBC': 0, 'WBC': 1, 'Platelets': 2}

def convert_xml_to_yolo(xml_path, img_w=640, img_h=480):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    lines = []
    for obj in root.findall('object'):
        cls = obj.find('name').text
        if cls not in CLASS_MAP: continue
        bb = obj.find('bndbox')
        xmin = float(bb.find('xmin').text)
        ymin = float(bb.find('ymin').text)
        xmax = float(bb.find('xmax').text)
        ymax = float(bb.find('ymax').text)
        cx = ((xmin+xmax)/2) / img_w
        cy = ((ymin+ymax)/2) / img_h
        w  = (xmax - xmin) / img_w
        h  = (ymax - ymin) / img_h
        lines.append(f'{CLASS_MAP[cls]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}')
    return lines

# Run conversion
xml_dir = 'BCCD_Dataset/BCCD/Annotations/'
out_dir = 'data/train/labels/'
os.makedirs(out_dir, exist_ok=True)
for xml_file in Path(xml_dir).glob('*.xml'):
    lines = convert_xml_to_yolo(str(xml_file))
    txt_path = out_dir + xml_file.stem + '.txt'
    with open(txt_path, 'w') as f:
        f.write('\n'.join(lines))
print('Conversion complete!')
