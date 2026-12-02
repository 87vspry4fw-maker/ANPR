DigitPositions = {2, 3}   #Positions that must be digits in "LL DD LLL"

def ConstrainedIndex(Scores, Classes, Position):
    WantDigit = Position in DigitPositions
    BestIndex, BestScore = None, float("-inf")
    for i, Name in enumerate(Classes):
        if Name.isdigit() == WantDigit and Scores[i] > BestScore:
            BestIndex, BestScore = i, Scores[i]
    if BestIndex is None:
        BestIndex = int(Scores.argmax())
    return BestIndex
