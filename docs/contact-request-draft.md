# Contact request draft: BlastoSPIM series-to-embryo mapping

Status: draft only. Nothing here is sent.

## When to send

Send the main email only if the split audit (see `blastospim-split-and-failures.md`) still cannot resolve the candidate chains. Send it to both corresponding authors. Send the short fallback to the dataset contact only if no reply arrives in two weeks.

## Main email

**To:** Lisa M. Brown <lbrown@flatironinstitute.org>; Eszter Posfai <eposfai@princeton.edu>

**Subject:** Request for the embryo mapping behind the public BlastoSPIM 1.0 archives

Dear Dr. Brown and Dr. Posfai,

I am Dave Bunten, a computational bio-imaging scientist who works on nuclear segmentation of early mouse embryos. Thank you for making the BlastoSPIM 1.0 images, annotations, and models public. I use the dataset in my research, and I cite it in my work.

I have a focused request. The public archives hold 573 annotated 3D images under 55 series keys on the BlastoSPIM website. The paper states that these images come from 31 embryos. The website splits the frames into train, validation, and test archives, but the public metadata does not say which series keys belong to the same embryo. For example, the paper describes acquisitions of 89 and 100 consecutive time points, and the corresponding series keys appear fragmented across the archive boundaries.

Because frames from one embryo land in different archives, an image-level split does not rule out leakage at the embryo level. For a scientifically valid held-out evaluation, I need to keep whole embryos out of validation and test. Can you share the series-to-embryo mapping for the 55 published series keys, per-frame embryo labels, or any similar table that you or the publisher hold?

I will use the mapping for non-commercial research only, and I will cite the paper and dataset. I am glad to join a short call if that is easier.

Thank you.

Best regards,
Dave Bunten

## Fallback email (short)

**To:** Hayden Nunley <hnunley@flatironinstitute.org> (listed as the dataset contact on the Figshare record)

**Subject:** BlastoSPIM 1.0 — series-to-embryo mapping question

Dear Dr. Nunley,

I am Dave Bunten, a computational bio-imaging scientist who uses the public BlastoSPIM 1.0 archives for non-commercial research and cites the paper and dataset. The website splits the 573 published frames across 55 series keys, and I cannot recover which keys come from the same embryo, so can you share the series-to-embryo mapping, per-frame embryo labels, or the name of a contact who holds them?

Best regards,
Dave Bunten

## What to do with a reply

1. Save the reply, with its date, in this directory. Do not commit private attachments. 2. Build the mapping as a table over the 55 series keys. 3. Check that every mapping row matches one series key from the publisher index. 4. Check that the mapped groups reproduce the reported sequence lengths, especially the chains of 89 and 100 frames. 5. Then freeze a verified-group manifest that records the mapping and the reply as its source. 6. Re-run the split audit against the verified groups before any new held-out claim. If no reply arrives, keep the split audit's inferred candidates as unverified and keep the present embargo on published validation and test data.

## Sources

- Nunley et al. (2024), *Development* 151(21): dev202817, doi:10.1242/dev.202817. Authors for correspondence: lbrown@flatironinstitute.org; eposfai@princeton.edu. https://pmc.ncbi.nlm.nih.gov/articles/PMC11574361
- Figshare record 26540593: dataset contact hnunley@flatironinstitute.org. https://plus.figshare.com/articles/dataset/Dataset_supporting_Nuclear_instance_segmentation_and_tracking_for_preimplantation_mouse_embryos_/26540593
- BlastoSPIM website (contact emails, archive counts): https://blastospim.flatironinstitute.org/ and https://blastospim.flatironinstitute.org/html/series.html
- Split audit facts (573 frames, 55 series keys, 89- and 100-frame chains): `blastospim-split-and-failures.md`
