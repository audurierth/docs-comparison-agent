import fitz

doc = fitz.open("/assets/docs/as_report/procedure.pdf")
whole_text = ""
for page in doc:
    whole_text+=page.get_text()
    whole_text+="\n"
print(whole_text)