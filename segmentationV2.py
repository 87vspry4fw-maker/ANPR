import cv2
from pathlib import Path

ScriptDir = Path(__file__).resolve().parent
InputDir = ScriptDir / "RealPlates"
OutputDir = ScriptDir / "Debugging"

class RealPlatesSegmentation:

    def __init__(self):
        #Tunable parameters (all scaled to the normalized height)
        self.TargetH = 128                          #Normalize every plate to this height first
        self.BandFraction = 0.16
        self.BGKernel = ((self.TargetH // 2) | 1,) * 2  #Background-estimate kernel (~65) for illumination flattening
        self.BlockSize = (self.TargetH // 3) | 1        #Adaptive-threshold block size (odd, ~43)
        self.AdaptC = 15                            #Adaptive-threshold constant - you raise it to drop more noise
        self.MorphKernel = (3, 3)                   #Close/open cleanup kernel
        self.MinHFrac = 0.4                        #Keep contours taller than 40% of plate height
        self.MinAR, self.MaxAR = 0.16, 1.0


    def Preprocess(self, ImagePath, HasBand):
        Grey = cv2.imread(str(ImagePath), cv2.IMREAD_GRAYSCALE)
        if Grey is None:
            raise FileNotFoundError(f"Could not read image: {ImagePath}")
        if HasBand:
            Cut = int(Grey.shape[1] * self.BandFraction)
            Grey = Grey[:, Cut:]
        #1. Normalize the size so the kernels below mean the same thing on every plate
        Scale = self.TargetH / Grey.shape[0]
        Grey = cv2.resize(Grey, None, fx=Scale, fy=Scale, interpolation=cv2.INTER_AREA)
        #2. Flatten illumination: estimate the background and divide it out from the image
        BG = cv2.morphologyEx(Grey, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, self.BGKernel))
        Flat = cv2.divide(Grey, BG, scale=255)
        Flat = cv2.medianBlur(Flat, 3)          #Kill 'salt-and-pepper' dust stuff before thresholding
        return Grey, Flat


    def Binarise(self, Flat):
        #3. Adaptive threshold
        Binary = cv2.adaptiveThreshold(Flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, self.BlockSize, self.AdaptC)
        #4. Morphology: CLOSE re-joins fragmented characters, OPEN removes dust and stuff
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, self.MorphKernel)
        Binary = cv2.morphologyEx(Binary, cv2.MORPH_CLOSE, k)
        Binary = cv2.morphologyEx(Binary, cv2.MORPH_OPEN, k)
        return Binary


    def MergeAndSplit(self, Boxes):
        #5. Use the known structure that assumes characters are around equal width. Fold fragments together, cut wide blobs (touching characters) apart, using the median width as a reference.
        if not Boxes:
            return Boxes
        Boxes = sorted(Boxes)
        MedianWidth = sorted(b[2] for b in Boxes)[len(Boxes) // 2]   #Median width is about one character

        #Merge: A tiny/negative gap whose union is still about one character wide = a fragmented character
        Merged = [list(Boxes[0])]
        for x, y, w, h in Boxes[1:]:
            px, py, pw, ph = Merged[-1]
            Gap = x - (px + pw)
            UnionW = max(px + pw, x + w) - min(px, x)
            if Gap < 0.15 * MedianWidth and UnionW <= 1.2 * MedianWidth:   #Union around 1 char wide = a fragment, not two chararacters
                nx, ny = min(px, x), min(py, y)
                Merged[-1] = [nx, ny, max(px + pw, x + w) - nx, max(py + ph, y + h) - ny]
            else:
                Merged.append([x, y, w, h])

        #Split: A box much wider than one chararacter = touching characters so cut it into 2 equal slices
        Out = []
        for x, y, w, h in Merged:
            n = round(w / MedianWidth)
            if n >= 2 and w > 1.6 * MedianWidth:
                for k in range(n):
                    x0 = x + (k * w) // n
                    x1 = x + ((k + 1) * w) // n
                    Out.append((x0, y, x1 - x0, h))
            else:
                Out.append((x, y, w, h))
        return Out


    def SegmentV2(self, ImagePath, HasBand=False, Debug=False):
        Grey, Flat = self.Preprocess(ImagePath, HasBand)
        Binary = self.Binarise(Flat)
        PlateH = Grey.shape[0]
        Contours, _ = cv2.findContours(Binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        Boxes = []
        Vis = cv2.cvtColor(Grey, cv2.COLOR_GRAY2BGR) if Debug else None
        for c in Contours:
            x, y, w, h = cv2.boundingRect(c)
            AR = w / h          #The ratio of the width to height
            Keep = h > self.MinHFrac * PlateH and self.MinAR < AR < self.MaxAR
            if Keep:
                Boxes.append((x, y, w, h))
            elif Debug:
                cv2.rectangle(Vis, (x, y), (x + w, y + h), (0, 0, 255), 1)   #Failed contour = red

        Boxes = sorted(self.MergeAndSplit(Boxes))
        if Debug:
            for x, y, w, h in Boxes:
                cv2.rectangle(Vis, (x, y), (x + w, y + h), (0, 200, 0), 2)   #Final box = green
        Crops = [Grey[y:y + h, x:x + w] for (x, y, w, h) in Boxes]   #Crop from plain grey
        if Debug:
            return Crops, Binary, Vis
        return Crops


if __name__ == "__main__":
    OutputDir.mkdir(exist_ok=True)
    ok = 0
    for p in sorted(InputDir.glob("*.png")):
        Plate = p.stem.upper()
        Crops, Binary, Vis = RealPlatesSegmentation.SegmentV2(p, HasBand=False, Debug=True)
        cv2.imwrite(str(OutputDir / f"{Plate}-Binary.png"), Binary)
        cv2.imwrite(str(OutputDir / f"{Plate}-Boxes.png"), Vis)
        Match = len(Crops) == len(Plate)
        ok += Match
        print(f"[{'OK' if Match else 'XX'}] {Plate}: {len(Crops)}/{len(Plate)} chars")
    print(f"\n{ok}/{len(list(InputDir.glob('*.png')))} plates at the correct character count")
    print(f"Annotated images (binary + boxes) in {OutputDir.name}/")
