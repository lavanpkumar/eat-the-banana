import gradio as gr
from fastai.vision.all import *
import pathlib
import platform
import torch

# Handle Windows/Linux path compatibility
if platform.system() == "Windows":
    pathlib.PosixPath = pathlib.WindowsPath
else:
    pathlib.WindowsPath = pathlib.PosixPath

# Load the trained model
learn = load_learner("model.pkl")

def classify_img(image):
    # 1. Unpack Gradio's payload if it sends a dictionary
    if isinstance(image, dict):
        image = image.get("composite") or image.get("background") or image.get("path")
        
    # 2. Convert to FastAI's PILImage format
    img = PILImage.create(image)
    
    # --- MANUAL PYTORCH INFERENCE ---
    # We bypass learn.predict() to avoid the dictionary/string crash
    x = learn.dls.after_item(img)
    x = x.unsqueeze(0)
    b = learn.dls.after_batch((x,))
    x_batch = b[0]
    
    device = next(learn.model.parameters()).device
    x_batch = x_batch.to(device)
    
    learn.model.eval()
    with torch.no_grad():
        out = learn.model(x_batch)
        probs = torch.softmax(out, dim=1)[0]
    # --------------------------------
    
    # 3. Figure out if it's fresh or rotten based on the model's vocab
    vocab = learn.dls.vocab
    pred_idx = probs.argmax().item()
    pred_class = str(vocab[pred_idx]).lower()
    
    # Map the prediction to the exact text you requested
    if "rotten" in pred_class:
        decision = "Don't Eat!"
    elif "fresh" in pred_class:
        decision = "Eat!"
    else:
        # Fallback: assume index 0 is Eat, index 1 is Don't Eat
        decision = "Eat!" if pred_idx == 0 else "Don't Eat!"

    # 4. Create the probability dictionary for the UI bar chart
    categories = ("Eat!", "Don't Eat!")
    prob_dict = dict(zip(categories, map(float, probs)))
    
    return decision, prob_dict

# Request standard PIL Image from Gradio
image = gr.Image(type="pil")

# Define two outputs: A big text box for the verdict, and the label for the graph
verdict = gr.Textbox(label="Verdict", text_align="center")
label = gr.Label(label="Confidence")

# Launch the Gradio app
demo = gr.Interface(
    fn=classify_img, 
    inputs=image, 
    outputs=[verdict, label],
    title="Banana Classifier: Eat or Don't Eat?",
    description="Upload a picture of a banana."
)
demo.launch(share=True)
