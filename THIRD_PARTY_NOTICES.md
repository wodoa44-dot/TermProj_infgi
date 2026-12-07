# Room Planner third-party notices

## CubiCasa5K dataset and derived artifacts

Ahti Kalervo, Juha Ylioinas, Markus Haikio, Antti Karhu and Juho Kannala,
CubiCasa5k (2019). Official record:
https://doi.org/10.5281/zenodo.2613548

Dataset images/annotations use **CC BY-NC-SA 4.0**:
https://creativecommons.org/licenses/by-nc-sa/4.0/
The three source examples are the first official test entries:
high_quality_architectural/1191, 2536 and 2530. Source images are unchanged;
predicted overlays and derived annotation masks are adaptations under the
same noncommercial/share-alike conditions. Provenance, archive members and
hashes are retained in `floorplan_backend/provenance.json`.

The expanded model analysis also uses 20 official validation and 20 additional
official test examples, identified by archive member and SHA256 in
`docs/model_evaluation/manifest.json`. Original evaluation files are acquired
by the developer setup script. The selected resized/colorized/error comparisons
embedded in `ModelAnalysis.html` are adaptations under the same CC BY-NC-SA 4.0
terms. Their selection for explanation does not change which images contribute
to the recorded evaluation metrics.

## CubiCasa5K source and checkpoint

https://github.com/CubiCasa/CubiCasa5k
Pinned source commit: c34440266665a11f4484eb06cd2e4b7d72ad76c1.
The source/model repository declares **CC BY-NC 4.0**, retained in
`floorplan_backend/vendor/CubiCasa5k/LICENSE`. This separate source license
does not replace the dataset's ShareAlike condition.

The authors' checkpoint is linked by their repository:
https://drive.google.com/uc?export=download&id=1gRB7ez1e4H7a9Y09lLqRuna0luZO5VRK
SHA-256: dd20b4e1bf1d670f2125107b079df06958b1ccd36e49a464ab739aeb00b8e7a2.
Large weights remain local and are not redistributed in Git/HTML. The model
architecture is unchanged. Four annotation-parser assignments explicitly
extract a matrix scalar for NumPy 2 compatibility; see the actual Git diff.

## Local browser geometry libraries

Polygon-clipping 0.15.7 (MIT):
https://github.com/mfogel/polygon-clipping/tree/v0.15.7
Its exact original UMD runtime, hash/provenance and full license are in
`dist/vendor`. Bundled dependency notices are preserved: splaytree (MIT),
robust-predicates (Unlicense), TypeScript generator helper (Apache 2.0).
The standalone HTML includes these full notices. No CDN is required.

Other installed Python libraries retain their respective upstream licenses;
environment pins do not change model/data rights. No general license is
inferred for all artifacts from any one component's software license.
# HAWPv3 structural line analysis

The optional line branch uses the official HAWPv3 implementation by Nan Xue
and collaborators, pinned at `92ae446875ef9296fc95de7313519aabd638ebb5`:
<https://github.com/cherubicXN/hawp>. Its inference subset is in
`floorplan_backend/vendor/hawp_inference`, with the original MIT license and a
per-file provenance manifest. Training-only CUDA encoding/registries are omitted;
retained inference arithmetic and the complete pretrained state are preserved.

The author-published `hawpv3-imagenet-03a84.pth` checkpoint is linked by the
official HAWPv3 documentation. It was trained on 100k ImageNet images, not on
floorplans. The official MD5 and measured SHA256/download URL are recorded in
`docs/structure_improvement/models.json`. No separate checkpoint license text is
provided there. Checkpoint files are not redistributed in Git and downloads are
explicit developer setup. Self-contained browser reports embed actual predictions.

The added `CubiCasa5k/floortrans/post_prosessing.py` uses the official
algorithms at the already pinned CubiCasa commit, with canonical source packaging,
and retains the existing CubiCasa source-license terms. No algorithm is changed. Structural use does not infer physical scale or
Door hinges. Floorplan image adaptations retain their existing attribution.

## SKv4 adaptation pilot

The 64/16/20 pilot uses the public
[Tristan12138/cubicasa5k-skv4 release](https://huggingface.co/datasets/Tristan12138/cubicasa5k-skv4/tree/d235c00ecc6994c97981330fd9d5a05f83e37d15),
a CubiCasa5K-derived corrected graph dataset by He Zhang (fpvec-lab).
Images and graph-derived target adaptations retain **CC BY-NC-SA 4.0**;
credit CubiCasa5K (Kalervo et al., 2019) and the SKv4 publisher.
RoomPlannerTraining.html embeds those resized scans and our predictions.
The source conversion includes ink/spur pruning, and these targets are not
the original semantic SVG masks. Hashes and identities are in
docs/gate_learning/manifest.json.

assets/gate_pilot contains our learned fusion tensors and parameter offsets
for selected native output layers. It contains no original backbone weights.
Applying offsets requires separately obtained official base checkpoints.
CubiCasa's source/model noncommercial conditions and dataset attribution
remain applicable. No additional license for the original HAWP checkpoint is
inferred from its MIT source license. These artifacts are for the course's
noncommercial research comparison; they do not grant new rights to base weights.
