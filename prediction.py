import sys
import json
from pathlib import Path

import torch
from PIL import Image

from model import CharCNN
from data import FolderAndExtras
from segmentationV2 import RealPlatesSegmentation
from plateFormat import ConstrainedIndex, DigitPositions

datas = FolderAndExtras()
Segment = RealPlatesSegmentation()

ScriptDir = Path(__file__).resolve().parent
Weights = ScriptDir / "CharCNNWeights.pt"
Classes = ScriptDir / "CharClasses.json"

Device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

if not Weights.exists() or not Classes.exists():
    raise SystemExit("Missing CharCNNWeights.pt / CharClasses.json. Train and save the model first.")
    #This ends the code before anything can crash

Classes = json.load(open(Classes))
Model = CharCNN(NumClasses=len(Classes)).to(Device)
Model.load_state_dict(torch.load(Weights, map_location=Device))
Model.eval()

Transform = datas.BuildTransform(Training=False)


def PredictPlate(ImagePath):
    Crops = Segment.SegmentV2(str(ImagePath), HasBand=False)    #Real photos so there's no GB band to cut (it's nice to see it there anyway)
    if not Crops:
        print("No characters found. Is the image cropped to just the plate (no GB band)?")
        return "", []

    UseFormat = len(Crops) == 7   #The LL DD LLL rule only applies to standard 7-chararacter plates
    RawChars, FinalChars, Confs = [], [], []
    with torch.no_grad():
        for i, Crop in enumerate(Crops):            #Loops through each character and saves the position as well as the crop itself
            #.convert("RGB") matches how the ImageFolder loaded crops during training
            x = Transform(Image.fromarray(Crop).convert("RGB")).unsqueeze(0).to(Device)  #turns the image into RGB, preprocesses it and turns it into a tensor - [1, 64, 64] becomes [1, 1, 64, 64]
            Logits = Model(x)[0].cpu()                  #The predictions returned for the character, and removes the batch dimension so [1, numclasses] becomes [numclasses]
            Probabilities = torch.softmax(Logits, dim=0)            #This turns the predictions into human probabilities
            RawChars.append(Classes[int(Logits.argmax())])          #This keeps the predictions

            if UseFormat:
                Index = ConstrainedIndex(Logits.tolist(), Classes, i)
            else:
                Index = int(Logits.argmax())            #It just uses the model's predictions if it's not a standard 7 characters
            FinalChars.append(Classes[Index])
            Confs.append(float(Probabilities[Index]))

    RawPlates = "".join(RawChars)           #The plate before any formatting - the model's true guess
    FinalPlates = "".join(FinalChars)           #The plate after being formatted

    print(f"Raw prediction:   {RawPlates}")
    if UseFormat:
        print(f"Format-corrected: {FinalPlates}   (UK LL DD LLL)")
        for i, (r, f) in enumerate(zip(RawChars, FinalChars)):          #Pairs the RawChars and the FinalChars
            if r != f:          #r is each RawChars, f is each FinalChars
                Slot = "digit" if i in DigitPositions else "letter"
                print(f"  pos {i}: {r} -> {f}  (must be a {Slot})")         #For printing, decides if the formatted character was a digit to letter or vice versa
    else:
        print(f"(segmented {len(Crops)} characters, not 7 - format rule skipped)")          #For the plates not following 7 characters
    print("Per-character confidence:")
    for c, p in zip(FinalChars, Confs):
        print(f"  {c}  {p:.2f}")            #Prints the confidences for each character
    return FinalPlates, list(zip(FinalChars, Confs))            #Sends these off to app.py for use in the website      


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python predictions.py <path-to-plate-image>")
    PredictPlate(sys.argv[1])           #Takes the <path-to-plate-image> path as a parameter
