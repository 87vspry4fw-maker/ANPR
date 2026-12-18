import model
from data import FolderAndExtras

datas = FolderAndExtras()

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

BuildTransform = datas.BuildTransform

Device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


TrainFull = ImageFolder("Characters", transform = BuildTransform(Training=True))
ValFull = ImageFolder("Characters", transform=BuildTransform(Training=False))


n = len(TrainFull)
Perm = torch.randperm(n)            #Makes a list of random integers from 0 to n (35,000)
nVal = n // 10          #Takes 10% of the entire dataset (would be 3,500) for validation
ValDataSet = Subset(ValFull, Perm[:nVal].tolist())
TrainDataSet = Subset(TrainFull, Perm[nVal:].tolist())

TrainLoader = DataLoader(TrainDataSet, batch_size=64, shuffle=True, num_workers=0)          #num_workers being zero means it works using the main process, no need to do multiple at once to 'overload the system'
ValLoader = DataLoader(ValDataSet, batch_size=64, shuffle=False, num_workers=0)

Model = model.CharCNN(NumClasses=len(TrainFull.classes)).to(Device)
Optim = torch.optim.Adam(Model.parameters(), lr=0.001)
LossFN = torch.nn.CrossEntropyLoss()

#This training uses the synthetic plates and characters

for Epoch in range(50):
    Model.train()           #Training mode
    RunningLoss = 0.0
    for x, y in TrainLoader:
        x, y = x.to(Device), y.to(Device)           #x = the crops, y = the right label
        Logits = Model(x)           #The raw predictions
        Loss = LossFN(Logits, y)            #Compares the predictions with the right labels
        Optim.zero_grad()           #Resets the gradients for the next batch - it avoids past batches adding to each other
        Loss.backward()         #Backpropogation
        Optim.step()            #The optimiser updates the parameters (would be at a learning rate of 0.001)
        RunningLoss += Loss.item() * y.size(0)          #The total loss from this batch
    TrainLoss = RunningLoss / len(TrainDataSet)
    
    Model.eval()            #Evaluation mode
    Correct = Total = 0
    with torch.no_grad():           #Turns off the gradient calculations, evaluation doesn't need this
        for x, y in ValLoader:
            x, y = x.to(Device), y.to(Device)
            Prediction = Model(x).argmax(dim=1)         #Finds the highest scoring class for each sample
            Correct += (Prediction == y).sum().item()
            Total += y.size(0)
    print(f"Epoch {Epoch+1}: Train Loss = {TrainLoss:.4f}, Val Accuracy = {Correct/Total:.3f}")


TestDataSet = ImageFolder("RealCharacters", transform=BuildTransform(Training=False))
ReMap = {TestDataSet.class_to_idx[c]: TrainFull.class_to_idx[c] for c in TestDataSet.classes}           #This makes sure both TestDataSet and TrainFull are using the same dictionary
TestDataSet.samples = [(path, ReMap[label]) for path, label in TestDataSet.samples]         #Updates the labels of each file to match this new dictionary
TestDataSet.targets = [label for _, label in TestDataSet.samples]           #Updates the targets (ignoring image paths)

TestLoader = DataLoader(TestDataSet, batch_size=64, shuffle=False, num_workers=0)


from collections import defaultdict

Model.eval()            #A final evaluation after training is over - uses the real plates to see how it did
Correct = Total = 0
PerClassTotal = defaultdict(int)
PerClassCorrect = defaultdict(int)          #These two keep track of how many per class, in total and correctly predicted
IdxToClass = {v: k for k, v in TrainFull.class_to_idx.items()}          #This bascially reverses class_to_idx, like "A" : 0 becomes 0 : "A"
with torch.no_grad():
    for x, y in TestLoader:
        x, y = x.to(Device), y.to(Device)
        Prediction = Model(x).argmax(dim=1)
        Correct += (Prediction == y).sum().item()
        Total += y.size(0)          #This is all the same as when training
        for true, pred in zip(y.tolist(), Prediction.tolist()):         #Converts the y labels and predicted labels into lists and pairs them
            PerClassTotal[true] += 1            #This counts each character per class when it appears
            if true == pred:
                PerClassCorrect[true] += 1          #This counts the correctly predicted ones
print(f"\nReal-plate test accuracy overall = {Correct/Total:.3f}  ({Correct}/{Total})")
Wrong = [(IdxToClass[c], PerClassCorrect[c], PerClassTotal[c]) for c in sorted(PerClassTotal) if PerClassCorrect[c] < PerClassTotal[c]]    
#This makes a list of all the characters predicted wrong at least once
if Wrong:
    print("Characters it got wrong:")
    for Char, CharCorrect, CharTotal in Wrong:
        print(f"  {Char}: {CharCorrect}/{CharTotal}")
else:
    print("All characters were classified correctly!")


torch.save(Model.state_dict(), "CharCNNWeights.pt")
import json; json.dump(TrainFull.classes, open("CharClasses.json", "w"))
#This saves the weights and classes