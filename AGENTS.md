# Agent Notes

## Reading Project Documents

Project Markdown documents are written in UTF-8. On Windows PowerShell, the default console encoding may display Chinese text as mojibake even when the file is valid.

Use explicit UTF-8 when reading Markdown files:

```powershell
Get-Content docs\3d_xpbd_simulation_plan.md -Encoding UTF8
```

For a quick preview:

```powershell
Get-Content docs\3d_xpbd_simulation_plan.md -Encoding UTF8 -TotalCount 40
```

Do not treat garbled Chinese output from plain `Get-Content` as evidence that the document is corrupted. Re-read with `-Encoding UTF8` before making edits or conclusions.

