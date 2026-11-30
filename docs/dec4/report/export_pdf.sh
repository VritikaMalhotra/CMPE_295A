#!/bin/sh
# Update every index and field in the built report (table of contents, lists of figures and tables), then export
# the PDF and an updated .docx with LibreOffice, headless.
#
# Why: the .docx from build_report.py carries Word fields that only an office program computes. A plain
# `soffice --convert-to pdf` skips that and prints "Error! No table of figures entries found."
# The update runs as a LibreOffice Basic macro in a throwaway user profile.
#
#   ./export_pdf.sh IN.docx OUT.pdf [OUT.docx]
set -eu
SOFFICE=${SOFFICE:-/Applications/LibreOffice.app/Contents/MacOS/soffice}
abs() { case "$1" in /*) echo "$1";; *) echo "$(pwd)/$1";; esac; }
IN=$(abs "$1"); PDF=$(abs "$2"); DOCX=${3:+$(abs "$3")}
# LibreOffice failed to load files from some deep temp paths, so stage everything under a plain /tmp folder.
WORK=$(mktemp -d /tmp/report_export.XXXXXX)
PROFILE="$WORK/profile"
trap 'rm -rf "$WORK"' EXIT
cp "$IN" "$WORK/in.docx"
"$SOFFICE" --headless --norestore -env:UserInstallation="file://$PROFILE" --terminate_after_init
LIB="$PROFILE/user/basic/Standard"
mkdir -p "$LIB"
cat > "$LIB/Module1.xba" <<'XBA'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE script:module PUBLIC "-//OpenOffice.org//DTD OfficeDocument 1.0//EN" "module.dtd">
<script:module xmlns:script="http://openoffice.org/2000/script" script:name="Module1" script:language="StarBasic">
Sub ExportReport
  On Error GoTo Fail
  Dim args(0) As New com.sun.star.beans.PropertyValue
  args(0).Name = &quot;Hidden&quot; : args(0).Value = True
  doc = StarDesktop.loadComponentFromURL(ConvertToURL(Environ(&quot;REPORT_IN&quot;)), &quot;_blank&quot;, 0, args())
  msg = &quot;&quot;
  For pass = 1 To 2
    idx = doc.getDocumentIndexes()
    For i = 0 To idx.getCount() - 1
      idx.getByIndex(i).update()
      If pass = 2 Then msg = msg &amp; idx.getByIndex(i).getName() &amp; Chr(10)
    Next
    doc.getTextFields().refresh()
    doc.refresh()
  Next
  Dim f(0) As New com.sun.star.beans.PropertyValue
  If Environ(&quot;REPORT_DOCX&quot;) &lt;&gt; &quot;&quot; Then
    f(0).Name = &quot;FilterName&quot; : f(0).Value = &quot;MS Word 2007 XML&quot;
    doc.storeToURL(ConvertToURL(Environ(&quot;REPORT_DOCX&quot;)), f())
  End If
  f(0).Name = &quot;FilterName&quot; : f(0).Value = &quot;writer_pdf_Export&quot;
  doc.storeToURL(ConvertToURL(Environ(&quot;REPORT_PDF&quot;)), f())
  doc.close(True)
  n = FreeFile
  Open Environ(&quot;REPORT_PDF&quot;) &amp; &quot;.indexes.txt&quot; For Output As #n
  Print #n, msg
  Close #n
  StarDesktop.terminate()
  Exit Sub
Fail:
  n = FreeFile
  Open Environ(&quot;REPORT_PDF&quot;) &amp; &quot;.indexes.txt&quot; For Output As #n
  Print #n, &quot;ERROR &quot; &amp; Err &amp; &quot; &quot; &amp; Error$ &amp; &quot; line &quot; &amp; Erl
  Close #n
  StarDesktop.terminate()
End Sub
</script:module>
XBA
[ -f "$LIB/script.xlb" ] || cat > "$LIB/script.xlb" <<'XLB'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE library:library PUBLIC "-//OpenOffice.org//DTD OfficeDocument 1.0//EN" "library.dtd">
<library:library xmlns:library="http://openoffice.org/2000/library" library:name="Standard" library:readonly="false" library:passwordprotected="false">
 <library:element library:name="Module1"/>
</library:library>
XLB
REPORT_IN="$WORK/in.docx" REPORT_PDF="$WORK/out.pdf" REPORT_DOCX="${DOCX:+$WORK/out.docx}" \
  "$SOFFICE" --headless --norestore -env:UserInstallation="file://$PROFILE" "macro:///Standard.Module1.ExportReport"
echo "indexes updated:"; cat "$WORK/out.pdf.indexes.txt"
grep -q '^ERROR' "$WORK/out.pdf.indexes.txt" && exit 1
mv "$WORK/out.pdf" "$PDF"; [ -n "${DOCX:-}" ] && mv "$WORK/out.docx" "$DOCX"
if pdftotext "$PDF" - 2>/dev/null | grep -q "Error!"; then echo "FAIL: the PDF still contains a field error" >&2; exit 1; fi
echo "wrote $PDF${DOCX:+ and $DOCX}"
