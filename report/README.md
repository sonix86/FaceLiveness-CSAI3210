# Report

Run the following commands from the project directory after installing the project dependencies. The first command is needed after a fresh clone.

    Copy-Item report/report_details.example.json report/report_details.json

    python report/generate_report.py --draft

Fill in `report_details.json` in English with your name, student ID, GitHub repository URL, and the details below. Keep the completed JSON and the PDF private. Git ignores the local details file and generated PDFs. Share the repository code and demo README according to the course instructions.

- Describe how you collected and labeled the recordings, which devices you used, and which conditions you varied. Include any additional dataset and its contribution if you used one.
- Describe two or three distinct observed failures in the `failures` array. Use `REAL` or `FAKE` for the expected label, and `REAL`, `FAKE`, or `NO FACE` for the observed output. Anonymize the notes and separate observations from likely causes. For live rehearsal failures, state where the observation came from.
- Write about half a page across the two ethics fields. Describe how you obtained consent, protected access, and plan to delete the data. Discuss who bears the cost of model errors, risks of misuse and surveillance, and limits of generalizing from your data. Update the AI disclosure to reflect your use.

After evaluation creates `runs/evaluation.json`, generate the submission PDF.

    python report/generate_report.py

Verify the identity, repository link, data counts and split, training settings, and computed rates before submission. The report accepts `--details`, `--evaluation`, and `--output` to change the input and output paths.
