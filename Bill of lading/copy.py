import os
import sys
import pandas as pd
from pdf2image import convert_from_path
import easyocr
import numpy as np
import re

EXCEL_FILE = 'cnn_bl_data.xlsx'

FIELDS = [
    'BL Number', 'Load Port', 'Discharge Port', 'Container Number', 'Container Type/Size',
    'Seal Number', 'Tare Weight', 'DG (Dangerous Goods)', 'REEFER', 'Set Temperature',
    'Reefer Unit', 'IMDG Class', 'UN Number', 'Flash Point', 'Flash Point Unit',
    'SOC (Shipper-Owned Container)', 'Shipper', 'Consignee'
]

# Function to extract text from images using EasyOCR
def extract_text_from_images(images):
    reader = easyocr.Reader(['en'])
    all_text = []
    for i, img in enumerate(images):
        result = reader.readtext(np.array(img), detail=0)
        page_text = '\n'.join(result)
        all_text.append({'Page': i+1, 'Text': page_text})
    return all_text

def extract_fields_from_text(text):
    def search(pattern, default=''):
        match = re.search(pattern, text, re.I)
        return match.group(1).strip() if match else default
    bl_number = search(r'Bill ?of ?Lading number\s*([A-Z0-9]+)')
    load_port = search(r'Port of Loading:?\s*([A-Za-z ,\-]+)')
    discharge_port = search(r'Port of Discharge:?\s*([A-Za-z ,\-]+)')
    container_number = search(r'(?:Container Serial NO\.|ContainerSerialNO\.)\s*([A-Z0-9]+)')
    container_type = search(r'(\d+X\d+FT ?[\dA-Za-z ]*SOC ISO TANK)') or search(r'(\d+X\d+FT ?[\dA-Za-z ]*SOCISOTANK)')
    seal_number = search(r'(?:and Seal no\.\)|andSealno\.\))?\s*([A-Za-z0-9]+)')
    net_weight = search(r'TOTAL ?NET ?WT\s*([\d,]+)\s*KGS') or search(r'Net ?Weight\s*([\d,]+)\s*kgs')
    gross_weight = search(r'TOTAL ?GROSS ?WT\s*([\d,]+)\s*KGS') or search(r'Gross ?Weight\s*([\d,]+)\s*kgs')
    if not net_weight or not gross_weight:
        match = re.search(r'(\d{1,3}(?:,\d{3})*)\s*kgs\s*(\d{1,3}(?:,\d{3})*)\s*kgs', text, re.I)
        if match:
            if not net_weight:
                net_weight = match.group(1)
            if not gross_weight:
                gross_weight = match.group(2)
    try:
        tare_weight = str(int(gross_weight.replace(',', '')) - int(net_weight.replace(',', '')))
    except Exception:
        tare_weight = ''
    dg = 'Yes' if re.search(r'DECLARATION OF HAZARDOUS|Dangerous Materials|IMCO ?CLASS|IMO ?Class', text, re.I) else 'No'
    reefer = search(r'REEFER')
    set_temp = search(r'Set Temperature:?\s*([\d.\-]+)')
    reefer_unit = search(r'Reefer Unit:?\s*([A-Za-z0-9]+)')
    imdg_class = (
        search(r'IMCO ?CLASS\s*:?\s*([\d.]+)') or
        search(r'IMDG ?Class\s*:?\s*([\d.]+)') or
        search(r'IMO ?Class\s*:?\s*([\d.]+)')
    )
    un_number = search(r'UN NO:?\s*([\d]+)') or search(r'UN-NO ?:?([\d]+)')
    flash_point = search(r'Flash Point:?\s*([\d.]+)')
    flash_point_unit = search(r'Flash Point Unit:?\s*([A-Za-z]+)')
    soc = 'Yes' if 'SOC ISO TANK' in text or 'SOCISOTANK' in text else 'No'
    shipper = search(r'Shipper:?\s*([A-Za-z0-9 &.,\-]+)')
    consignee = search(r'Consignee:?\s*\(if.*?\)\s*([A-Za-z0-9 &.,\-]+)')
    if not consignee:
        consignee = search(r'Consignee:?\s*([A-Za-z0-9 &.,\-]+)')
    return [
        bl_number, load_port, discharge_port, container_number, container_type, seal_number,
        tare_weight, dg, reefer, set_temp, reefer_unit, imdg_class, un_number, flash_point,
        flash_point_unit, soc, shipper, consignee
    ]

def analyze_pdf(pdf_path):
    # Convert PDF to images
    images = convert_from_path(pdf_path, dpi=300)
    # Extract text from images
    text_data = extract_text_from_images(images)
    ocr_text = '\n'.join([d['Text'] for d in text_data])
    data_row = extract_fields_from_text(ocr_text)
    return data_row

def write_to_excel(data_row, pdf_path):
    df = pd.DataFrame([data_row], columns=FIELDS)  # type: ignore
    mode = 'a' if os.path.exists(EXCEL_FILE) else 'w'
    header = not os.path.exists(EXCEL_FILE)
    if mode == 'a':
        with pd.ExcelWriter(EXCEL_FILE, mode=mode, engine='openpyxl', if_sheet_exists='overlay') as writer:
            df.to_excel(writer, sheet_name=os.path.basename(pdf_path)[:28] + '_cnn', index=False, header=header)
    else:
        with pd.ExcelWriter(EXCEL_FILE, mode=mode, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name=os.path.basename(pdf_path)[:28] + '_cnn', index=False, header=header)

def main(pdf_path):
    data_row = analyze_pdf(pdf_path)
    write_to_excel(data_row, pdf_path)
    print(f"CNN-based OCR insights from {pdf_path} written to {EXCEL_FILE}.")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python cnn_bl_analysis.py <BL_PDF_FILE>")
        sys.exit(1)
    main(sys.argv[1]) 