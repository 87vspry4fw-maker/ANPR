DigitPositions = {2, 3}   # 0-indexed positions that must be digits in "LL DD LLL"

def PositionWantsDigit(Position):
    return Position in DigitPositions

def ConstrainedIndex(Scores, Classes, Position):
    WantDigit = PositionWantsDigit(Position)
    BestIndex, BestScore = None, float("-inf")
    for i, (Name, Score) in enumerate(zip(Classes, Scores)):
        Allowed = Name.isdigit() if WantDigit else Name.isalpha()
        if Allowed and Score > BestScore:
            BestIndex, BestScore = i, Score
    if BestIndex is None:
        BestIndex = int(Scores.argmax())
    return BestIndex
