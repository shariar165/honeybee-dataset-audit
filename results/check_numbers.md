| ID | Quantity | Paper | Recomputed | Match | Source |
|---|---|---|---|---|---|
| T1-seg | files after segmentation (total) | 8881 | 8881 | yes | data/file_list.csv |
| T1-aug | aug_* copies (total) | 3057 | 3057 | yes | data/file_list.csv |
| T1-orig | originals (total) | 5824 | 5824 | yes | data/file_list.csv |
| abs-aug% | aug share of cleaned images | 34.4 | 34.4 | yes | data/file_list.csv |
| abs-89 | aug share in three smallest classes | 89 | 89 | yes | data/file_list.csv |
| T1-abdomen  | abdomen of abnormal bees: seg / aug / orig | 368/328/40 | 368/328/40 | yes | data/file_list.csv |
| T1-discolor | discolored body (honey bee): seg / aug / orig | 453/404/49 | 453/404/49 | yes | data/file_list.csv |
| T1-external | external parasite: seg / aug / orig | 4129/628/3501 | 4129/628/3501 | yes | data/file_list.csv |
| T1-healthy  | healthy honey bee photo: seg / aug / orig | 2436/371/2065 | 2436/371/2065 | yes | data/file_list.csv |
| T1-honey be | honey bee deformed wing: seg / aug / orig | 1495/1326/169 | 1495/1326/169 | yes | data/file_list.csv |
| vds-total | VarroaDataset gt entries | 13509 | 13509 | yes | gt.csv |
| vds-l1 | label 1 entries | 3083 | 3083 | yes | gt.csv |
| vds-l3 | label 3 entries | 864 | 864 | yes | gt.csv |
| vds-inf | labels 1+3 (published infected = 3,947, Zenodo page) | 3947 | 3947 | yes | gt.csv; zenodo.org/records/4085044 |
| vds-l0 | label 0 entries (published healthy = 9,562) | 9562 | 9562 | yes | gt.csv; Zenodo page |
| vds-l0-nobox | label-0 entries with a box | 0 | 0 | yes | gt.csv |
| vds-l13-box | label-1/3 entries without a box | 0 | 0 | yes | gt.csv |
| vds-boxrange | boxes per infested entry (min-max) | 1-3 | 1-3 | yes | gt.csv |
| vds-boxsize | median box size (w x h, px) | 32x31 | 32x31 | yes | gt.csv |
| vds-other | labels other than 0/1/3 | 0 | 0 | yes | gt.csv |
| prov-vds | VarroaDataset originals (all in parasite) | 3446 / 3446 | 3446 / 3446 | yes | file names vs gt.csv |
| prov-bee | BeeImage originals (all in healthy) | 1352 / 1352 | 1352 / 1352 | yes | file names vs bee_data.csv |
| prov-web | web originals per class (abd, dis, par, hea, def) | 40, 49, 55, 713, 169 | 40, 49, 55, 713, 169 | yes | file names |
| abs-98.4 | share of parasite originals from VarroaDataset | 98.4 | 98.4 | yes | file names vs gt.csv |
| vds-ours-inf | our VDS frames annotated infested (1 / 3 / total) | 855 / 256 / 1111 | 855 / 256 / 1111 | yes | gt.csv labels of our frames |
| vds-ours-hea | our VDS frames annotated healthy | 2335 | 2335 | yes | gt.csv labels of our frames |
| abs-67.8 | share of our VDS frames annotated healthy | 67.8 | 67.8 | yes | gt.csv |
| vds-32.2 | share annotated infested | 32.2 | 32.2 | yes | gt.csv |
| two-thirds | share of parasite originals labeled healthy by source (two-thirds) | 66.7 | 66.7 | yes | gt.csv |
| two-per-one | mite-free per infested frame in parasite class (two to one) | 2.1 | 2.1 | yes | gt.csv |
| prov-4798 | originals matching a public dataset | 4798 | 4798 | yes | file names |
| vds-splits | gt split of our frames | train | train | yes | gt.csv |
| vds-videos | frames per video | 2637, 804, 5 | 2637, 804, 5 | yes | gt.csv |
| vds-share | infested share, our copy vs whole video | 37.1 vs 37.8; 16.3 vs 16.6 | 37.1 vs 37.8; 16.3 vs 16.6 | yes | gt.csv |
| vds-subset | our frames / all frames of the two videos | 2637/3839, 804/2018 | 2637/3839, 804/2018 | yes | gt.csv |
| bee-health | BeeImage metadata health of matches | healthy | healthy | yes | bee_data.csv |
| bee-loc | BeeImage location of matches | Saratoga, CA, USA | Saratoga, CA, USA | yes | bee_data.csv |
| bee-sess | BeeImage sessions (count) | 6 | 6 | yes | file-name prefix |
| size-med | median JPEG size KB (VDS, BeeImage, web) | 17.8, 10.1, 11.9 | 17.8, 10.1, 11.9 | yes | data/file_list.csv |
| tab3-d | Table III row (d) acc | bal [CI]; CI is Monte Carlo, tolerance 0.3 pp | 98.7 | 82.5 [78.3, 86.4] | 98.7 | 82.5 [78.3, 86.4] | yes | OOF effnet_random; independent bootstrap gave [78.5, 86.4] |
| tab3-d' | Table III row (d') acc | bal [CI]; CI is Monte Carlo, tolerance 0.3 pp | 58.6 | 71.7 [67.9, 75.7] | 58.6 | 71.7 [67.9, 75.7] | yes | OOF effnet_random vs source labels; independent bootstrap gave [67.9, 75.7] |
| tab3-e | Table III row (e) acc | bal [CI]; CI is Monte Carlo, tolerance 0.3 pp | 59.1 | 67.0 [63.5, 70.5] | 59.1 | 67.0 [63.5, 70.5] | yes | OOF effnet_group; independent bootstrap gave [63.3, 70.6] |
| tab3-e' | Table III row (e') acc | bal [CI]; CI is Monte Carlo, tolerance 0.3 pp | 60.9 | 64.0 [60.3, 67.5] | 60.9 | 64.0 [60.3, 67.5] | yes | OOF effnet_group vs source labels; independent bootstrap gave [60.2, 67.7] |
| cam-rand | random CV: infested called parasite / mite-free called parasite | 1110/1111; 2334/2335 | 1110/1111; 2334/2335 | yes | OOF effnet random |
| cam-rand-p | random CV Fisher p | 0.54 | 0.54 | yes | OOF effnet random |
| prec-n | random CV: number of parasite predictions | 3494 | 3494 | yes | OOF effnet random |
| prec-fix | random CV: parasite precision vs source labels / folder labels | 33.0 / 99.8 | 33.0 / 99.8 | yes | OOF effnet random |
| rec-par | random CV parasite recall | 99.6 | 99.6 | yes | OOF effnet random |
| cam-effnet_group | EffNet group: share called parasite (infested vs mite-free); OR [Woolf CI] | 56.4 vs 22.8; OR 4.4 [3.8, 5.1] | 56.4 vs 22.8; OR 4.4 [3.8, 5.1] | yes | OOF effnet_group |
| cam-swin_group | Swin group: share called parasite (infested vs mite-free); OR [Woolf CI] | 57.2 vs 27.9; OR 3.4 [3.0, 4.0] | 57.2 vs 27.9; OR 3.4 [3.0, 4.0] | yes | OOF swin_group |
| cam-eff-p | EffNet group Fisher p < 1e-80 | True | True | yes | OOF effnet group |
| cam-pervideo | per-video OR (EffNet: 09-20, 08-30 | Swin: 09-20, 08-30) | 6.4, 2.3 | 5.2, 1.1 | 6.4, 2.3 | 5.2, 1.1 | yes | OOF group CV |
| missed | EffNet group: missed infested predicted deformed wing / healthy | 309 / 156 | 309 / 156 | yes | OOF effnet group |
| hea-src | Healthy recall, BeeImage and web, EffNet and Swin group CV: all in 0.98-0.99 | True | True | yes | OOF group CV: 0.991, 0.985, 0.981, 0.989 |
| web-par | web parasite recall random / group | 42/55, 38/55 | 42/55, 38/55 | yes | OOF |
| mcn | McNemar EffNet-only vs Swin-only correct; exact p | 476 vs 595; 3e-04 | 476 vs 595; 3e-04 | yes | OOF group CV |
| mcn-src | discordant by source (VDS; BeeImage; web) | 443 vs 570; 20 vs 6; 13 vs 19 | 443 vs 570; 20 vs 6; 13 vs 19 | yes | OOF group CV |
| tab4-effnet_ce_random | Table IV effnet_ce_random: pooled acc, bal, recalls | 98.7 82.5 .475 .776 .996 .995 .882 | 98.7 82.5 .475 .776 .996 .995 .882 | yes | experiment log, final table |
| tab4-effnet_ce | Table IV effnet_ce: pooled acc, bal, recalls | 59.1 67.0 .275 .857 .342 .989 .888 | 59.1 67.0 .275 .857 .342 .989 .888 | yes | experiment log, final table |
| tab4-effnet_cbfocal | Table IV effnet_cbfocal: pooled acc, bal, recalls | 56.6 67.3 .425 .796 .310 .974 .858 | 56.6 67.3 .425 .796 .310 .974 .858 | yes | experiment log, final table |
| tab4-effnet_focal_minaug | Table IV effnet_focal_minaug: pooled acc, bal, recalls | 45.7 55.8 .250 .714 .127 .995 .704 | 45.7 55.8 .250 .714 .127 .995 .704 | yes | experiment log, final table |
| tab4-resnet50_ce | Table IV resnet50_ce: pooled acc, bal, recalls | 60.3 66.6 .400 .796 .366 .991 .775 | 60.3 66.6 .400 .796 .366 .991 .775 | yes | experiment log, final table |
| tab4-swin_t_ce | Table IV swin_t_ce: pooled acc, bal, recalls | 61.2 69.6 .400 .837 .378 .984 .882 | 61.2 69.6 .400 .837 .378 .984 .882 | yes | experiment log, final table |
| fold0 | fold 0: test parasite / train parasite | 3446 / 55 | 3446 / 55 | yes | experiment log |
| fold-sizes | group-CV fold test sizes (min-max) | 114-3662 | 114-3662 | yes | experiment log |
| aa-wilson | Abn. Abdomen recall CE 11/40 [CI]; CB-Focal 17/40 [CI] | 0.275 [0.16, 0.43]; 0.425 [0.29, 0.58] | 0.275 [0.16, 0.43]; 0.425 [0.29, 0.58] | yes | Wilson on log recalls (.275 x 40 = 11, .425 x 40 = 17) |
| tab4oof-effnet_ce_random | Table IV effnet_ce_random from OOF file (exact) | 98.7 82.5 .475 .776 .996 .995 .882 | 98.7 82.5 .475 .776 .996 .995 .882 | yes | OOF effnet_random |
| tab4oof-effnet_ce | Table IV effnet_ce from OOF file (exact) | 59.1 67.0 .275 .857 .342 .989 .888 | 59.1 67.0 .275 .857 .342 .989 .888 | yes | OOF effnet_group |
| tab4oof-effnet_cbfocal | Table IV effnet_cbfocal from OOF file (exact) | 56.6 67.3 .425 .796 .310 .974 .858 | 56.6 67.3 .425 .796 .310 .974 .858 | yes | OOF effnet_cbfocal |
| tab4oof-effnet_focal_minaug | Table IV effnet_focal_minaug from OOF file (exact) | 45.7 55.8 .250 .714 .127 .995 .704 | 45.7 55.8 .250 .714 .127 .995 .704 | yes | OOF effnet_focal_minaug |
| tab4oof-resnet50_ce | Table IV resnet50_ce from OOF file (exact) | 60.3 66.6 .400 .796 .366 .991 .775 | 60.3 66.6 .400 .796 .366 .991 .775 | yes | OOF resnet50_ce |
| tab4oof-swin_t_ce | Table IV swin_t_ce from OOF file (exact) | 61.2 69.6 .400 .837 .378 .984 .882 | 61.2 69.6 .400 .837 .378 .984 .882 | yes | OOF swin_group |
| folds-perfold | logged per-fold acc and bal acc reproduced from OOF files + reproduced folds (mismatches) | 0 | 0 | yes | 19 per-fold results in the log |
| folds-repro | logged group folds reproduced fold by fold from groups.csv (scikit-learn < 1.8 shuffle) | True | True | yes | analysis/reproduce_group_folds.py |
| folds-vds | VarroaDataset frames per reproduced test fold | 3446, 0, 0, 0, 0 | 3446, 0, 0, 0, 0 | yes | analysis/reproduce_group_folds.py |
| aug-match | copies matched (>=30 inliers) / same class / other class | 1027 / 1021 / 6 | 1027 / 1021 / 6 | yes | aug_matches.csv |
| aug-src | same-class matches whose original is a web image | 1021/1021 | 1021/1021 | yes | aug_matches.csv + provenance |
| aug-orig | originals with a matched copy: abd, dis, def, par | 28/40, 29/49, 141/169, 54/55 | 28/40, 29/49, 141/169, 54/55 | yes | aug_matches.csv |
| probe-maj | debiased majority share | 60.1 | 60.1 | yes | results/probes.json |
| probe-T1-rand | T1 debiased random acc (bal) | 89.9 (40.3) | 89.9 (40.3) | yes | results/probes.json |
| probe-T1-held | T1 dataset held out acc (bal) | 38.8 (21.2) | 38.8 (21.2) | yes | results/probes.json |
| probe-T2-rand | T2 debiased random acc (bal) | 92.9 (50.0) | 92.9 (50.0) | yes | results/probes.json |
| probe-T2-held | T2 dataset held out acc (bal) | 24.2 (22.2) | 24.2 (22.2) | yes | results/probes.json |
| probe-T3-rand | T3 debiased random acc (bal) | 90.1 (39.0) | 90.1 (39.0) | yes | results/probes.json |
| probe-T3-held | T3 dataset held out acc (bal) | 22.2 (14.3) | 22.2 (14.3) | yes | results/probes.json |
| probe-T4-rand | T4 debiased random acc (bal) | 93.0 (51.9) | 93.0 (51.9) | yes | results/probes.json |
| probe-T4-held | T4 dataset held out acc (bal) | 24.0 (23.0) | 24.0 (23.0) | yes | results/probes.json |
| probe-grp | grouped (video/session/cluster) acc range | 81.6-87.2 | 81.6-87.2 | yes | results/probes.json |
| probe-held-bal | dataset held out bal acc range | 14.3-23.0 | 14.3-23.0 | yes | results/probes.json |
