DigitPositions = {2, 3}   #Positions that must be digits in "LL DD LLL"

def ConstrainedIndex(Scores, Classes, Position):
    WantDigit = Position in DigitPositions          #Checks the given position is a digit or not
    BestIndex, BestScore = None, float("-inf")          #I used negative infinity 'cause all the scores are guaranteed to be higher than this
    for i, Name in enumerate(Classes):
        if Name.isdigit() == WantDigit and Scores[i] > BestScore:
             #Checks the character is a digit or not and is compared to WantDigit, it also checks if the current character has a higher score than the current BestScore character
            BestIndex, BestScore = i, Scores[i]         #If it's true, the current character becomes the new best
    if BestIndex is None:
        BestIndex = int(Scores.argmax())
    #Incase the class list doesn't have any digits, it'll just use the original best scoring character
    return BestIndex
