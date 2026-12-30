"""Evaluation: the only code that opens reference/.

It may import checked_reasons (the method never imports it back). Gold is read only after the run it scores is
sealed: dev gold after dev_opened.json exists, held-out gold after opened.json exists, the room sample's gold
after room_opened.json exists. The markers are the current study's (config.STUDY): v1's in reference/, v2's in
reference/v2/ (v2 has no room opening), and an opening releases only the ids of its own study's splits file.
"""
