# Converts final post-processed image to text
import jiwer
import string
import pytesseract
import cv2

# Set to use only all upper/lower/digits for now, maybe we should consider revising method to only upper case if accuracy for specific upper/lower characters are low 
character_set = string.ascii_uppercase + string.ascii_lowercase + string.digits

# Specify OCR configuration
tesseract_config_options = (
    "--psm 11 "              # Assumes image is scattered sparse text
    "-c load_system_dawg=0 " # Disable larger dictionary to avoid ocr inferencing
    "-c load_freq_dawg=0 "   # Disable smaller dictionary to avoid ocr inferencing
    f"-c tessedit_char_whitelist={character_set}" # Block punctuation hallucinations from residual noise
)

def read_text(image):
    """ 
    Read text from input image. Convert the input photo to grayscale since OpenCV stores images as 
    BGR and Pytesseract assumes it as RGB which potentially could affect the brightness.
    This seems to be the convention that is used for OCRs.

    image: post processed image data 

    * Note: As is, we are not considering spaces between characters as an error. This may be something to reconsider
    """

    # Convert color image to grayscale (if in grayscale already and we try to convert again an error appears)
    if image.ndim == 3:                                    
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)     
    else:                                                  
        gray = image

    text = pytesseract.image_to_string(gray, config=tesseract_config_options)
    ocr_result = "".join(text.split()) # Remove spaces between characters
    return ocr_result

def accuracy_rate(ground_truth_txt, ocr_result, ignore_case=False):
    """ 
    For accuracy, use the standard OCR edit distance metric which tells us
    how many edits to make the read string into the ground truth string

    ignore_case: determines whether we want to ignore upper/lower case when calculating accuracy
    """

    if ignore_case: # Convert everything to lowercase. Accuracy = 1 - Character Error Rate
        return max(0.0, 1 - jiwer.cer(ground_truth_txt.lower(), ocr_result.lower()))

    return max(0.0, 1 - jiwer.cer(ground_truth_txt, ocr_result))