"""Evaluation: the only code that opens reference/.

It may import checked_reasons (the method never imports it back). Gold is read only after the run it scores is
sealed: dev gold after dev_opened.json exists, held-out gold after opened.json exists, the room sample's gold
after room_opened.json exists.
"""
