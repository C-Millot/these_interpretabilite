Text writing preferences: "UTF-8"
# Author: Carole MILLOT
# This script extracts the mean Center of Gravity of .wav files for each label in the associated TextGrid.

dossier$ = "files/"
regexp$ = dossier$ + "*.TextGrid"

liste = Create Strings as file list: "fileList", regexp$

result$ = dossier$ + "cogMeasures.txt"
fileappend 'result$' Fichier 'tab$' Label 'tab$' seg_Start 'tab$' seg_End 'tab$' t 'tab$' t_ms 'tab$' CoG 'tab$' 'newline$'

nombreFichiers = Get number of strings

for j from 1 to nombreFichiers
    select 'liste'

    fichier$ = Get string: j

    tg$ = dossier$ + fichier$
    textgrid = Read from file: tg$
    sn$ = dossier$ + fichier$ - ".TextGrid" + ".wav"
    son = Read from file: sn$

    select 'textgrid'

    nb_intervalles = Get number of intervals: 3

    for i from 1 to nb_intervalles
      select 'textgrid'
      label$ = Get label of interval: 3, i
      labelBeg = Get start time of interval: 3, i
      labelEnd = Get end time of interval: 3, i
      labelDuree = labelEnd - labelBeg
      select 'son'
      part = Extract part: labelBeg, labelEnd, "rectangular", 1, "no"
      spectrum = To Spectrum: "yes"
      cog = Get centre of gravity: 2.0
      select selected()
      Remove
      select 'part'
      Remove
      fileappend 'result$' 'fichier$' 'tab$' 'label$' 'tab$' 'labelBeg' 'tab$' 'labelEnd' 'tab$' 'i' 'tab$' 'labelDuree' 'tab$' 'cog' 'newline$'
    endfor

    select 'textgrid'
    Remove
    select 'son'
    Remove
endfor
