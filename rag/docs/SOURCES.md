# Reference documents for the advisor

The PDFs are not stored in git (size and licences). Download them with

    python -m rag.scripts.download_docs

then (only for scanned PDFs) `python -m rag.scripts.ocr_pdf rag/docs/tnau_apple.pdf`.

| File | Source |
| --- | --- |
| tnau_apple.pdf (scanned, needs OCR) | TNAU IPM package: Apple, https://agritech.tnau.ac.in/crop_protection/crop_pdf/apple.pdf |
| illinois_managing_diseases.pdf | University of Illinois Extension, Managing Diseases, https://extension.illinois.edu/sites/default/files/managing_diseases_2022web.pdf |
| uw_tar_spot.pdf | UW-Madison, Tar Spot of Trees and Shrubs, https://pddc.wisc.edu/wp-content/blogs.dir/39/files/Fact_Sheets/FC_PDF/Tar_Spot_of_Trees_and_Shrubs.pdf |
| lsu_plant_disease_guide_2026.pdf | LSU AgCenter 2026 Louisiana Plant Disease Management Guide, https://www.lsuagcenter.com/~/media/system/5/3/6/2/5362dc7005424f25e11bf12d4325a3f3/p1802b_2026-louisianaplantdiseasemanagementguide_rh326pdf.pdf (this host sometimes blocks scripts: save it by hand from the browser) |

The longer list of candidate sources is in `Trusted documents for the crop disease RAG.xlsx`.
