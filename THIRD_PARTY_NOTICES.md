# Third-Party Notices & Model Database Attribution

OmniLocus is licensed under the MIT License (see `LICENSE`). It links against or invokes the following open-source software components and reads user-installed upstream rule and profile-HMM databases.

## 1. Linked and Runtime Software Dependencies

| Component | Role in OmniLocus | License | Upstream Project |
| :--- | :--- | :--- | :--- |
| **HMMER3 (`libhmmer`) & Easel (`libeasel`)** | Profile-HMM parsing, calibration, and Stage-2 Viterbi/Forward/Domain verification | BSD-3-Clause | https://github.com/EddyRivasLab/hmmer |
| **Prodigal** | Optional external subprocess for prokaryotic ORF prediction on nucleotide FASTA inputs | GPL-3.0 | https://github.com/hyattpd/Prodigal |
| **zlib** | Transparent reading of `.gz` compressed FASTA, GenBank, and protein FASTA files | zlib License | https://zlib.net/ |

## 2. Third-Party Rule and HMM Databases (Not Redistributed)

OmniLocus **does not** bundle or redistribute third-party rule definitions or profile-HMM databases from antiSMASH, gutSMASH, DefenseFinder, MacSyFinder, smCOGs, or ResFams. Users install official upstream model packages independently under each upstream project's license and point OmniLocus to those directories via environment variables (`OMNILOCUS_DB`, `OMNILOCUS_MODELS`, `OMNILOCUS_DEFENSEFINDER_MODELS`) or CLI flags (`--data`, `--data-<sys>`, `--smcogs-db`, `--resfam-db`, `--custom-macsy`).

| Upstream Resource | License / Terms | Official Source |
| :--- | :--- | :--- |
| **antiSMASH 8** detection rules & HMMs | AGPL-3.0 | https://github.com/antismash/antismash |
| **gutSMASH** detection rules & HMMs | AGPL-3.0 | https://github.com/victoriapascal/gutsmash |
| **DefenseFinder models** (`DefenseFinder` & `RM`) | GPL-3.0 | https://github.com/mdmparis/defense-finder-models |
| **MacSyFinder model packs** (`TXSScan`, `CONJScan`, `CasFinder`) | CC-BY-NC-SA 4.0 / GPL-3.0 (see each pack) | https://github.com/macsy-models |
| **smCOGs** HMM database | antiSMASH database terms | https://antismash.secondarymetabolites.org/ |
| **ResFams** HMM database | Academic / upstream terms | https://www.dantaslab.org/resfams |

Please check the license of each upstream model collection before commercial or redistribution use, and cite the corresponding upstream publications alongside OmniLocus.
