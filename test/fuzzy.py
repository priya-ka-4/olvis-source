import re, difflib
def score(text):
    letters = re.sub(r"[^a-z ]", "", text.lower()).split()
    best=0; best_n=0
    for n in range(1,4):                       # first 1..3 words joined
        cand="".join(letters[:n])
        for target in ("heyolvis","hiolvis","olvis"):
            r=difflib.SequenceMatcher(None,cand,target).ratio()
            if r>best: best,best_n=r,n
    return round(best,2), best_n
pos=["He always, what time it is?","Hail, Olvis","Hail, Whiz!","Hey Olvis","Hey, all this.","Hi, Elvis, what time is it?","Hey, overs!","Olvis open youtube","Hey Elvis","hey olives","Ale, whiz","Hey Alvis"]
neg=["Hello everyone, how are you?","I like Elvis Presley songs.","Hey Alexa","We did all this today.","He always forgets his keys","Hey what's up","Hail Mary","How was your day","Oh well","Hey, honey","Hey listen","Hey guys","Always be kind","Hey Siri","Hello","Hey, Olivia","Hi there","Hey it's me"]
for t in pos: print("POS", score(t), t)
for t in neg: print("NEG", score(t), t)
