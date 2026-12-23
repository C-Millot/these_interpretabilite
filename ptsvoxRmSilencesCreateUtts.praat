Text writing preferences: "UTF-8"
# Author: Carole MILLOT
# This script reads a .wav file from the PTSVOX corpus and its associated TextGrid. Using the TextGrid, it first removes silences annotated as [pause] longer than 0.5s.
# Then, it concatenates back the file and cuts it in 3 seconds utterances.

dossier$ = "files/"
regexp$ = dossier$ + "*.textgrid"

liste = Create Strings as file list: "fileList", regexp$

nombreFichiers = Get number of strings

for i from 1 to nombreFichiers
    select 'liste'

    fichier$ = Get string: 46

tg$ = dossier$ + fichier$
textgrid = Read from file: tg$
sn$ = dossier$ + fichier$ - ".mix.textgrid" + ".wav"
son = Read from file: sn$

    select 'textgrid'

    nb_intervalles = Get number of intervals: 1
    debut = 0
    fin = 0
    debutInter = 0
    finInter = 0
    compteurPause = 0
    labelEndSave = 0

    for i from 1 to nb_intervalles
      selectObject: textgrid
      label$ = Get label of interval: 1, i
      labelBeg = Get start time of interval: 1, i
      labelEnd = Get end time of interval: 1, i
      labelDuree = labelEnd - labelBeg
      if label$ == "[pause]" and labelDuree > 0.5
	compteurPause = compteurPause + 1
	finInter = labelBeg
	debutInter = labelEndSave
	selectObject: son
	Extract part: debutInter, finInter, "rectangular", 1, "no"
	if compteurPause > 1
	  soundPrec = selected() - 1
	  plusObject: soundPrec
	  Concatenate
	  selectObject: soundPrec
	  Remove
	endif
        labelEndSave = labelEnd
      endif
    endfor

    selectObject: "Sound chain"
    dureeChain = Get total duration
    debutExtrait = 0
    finExtrait = 3

    while finExtrait <= dureeChain
      selectObject: "Sound chain"
      Extract part: debutExtrait, finExtrait, "rectangular", 1, "no"
      nameExtrait$ = string$: debutExtrait
      Save as WAV file: "newFiles/" + fichier$ - ".corr.textgrid" + "_" + nameExtrait$ + ".wav"
      Remove
      debutExtrait = finExtrait
      finExtrait = finExtrait + 3
    endwhile

    selectObject: textgrid
    plusObject: son
    Remove
endfor
