"""Bounded live official-notice retrieval; cached visual features are not identities."""
from __future__ import annotations
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from .encoder import ResNet18Encoder, open_rgb, pixel_hash
from .public_api import PublicAnimalClient, PublicAPIError, DEFAULT_CACHE, download_public_image, prune_cache


def search_public(image, kind, start_date, end_date, *, region="", district="", breed="", top_k=10, min_similarity=.6, use_detection=True):
    if not 1 <= top_k <= 50 or not 0 <= min_similarity <= 1:
        raise ValueError("Candidate count must be 1–50 and similarity cutoff 0–1.")
    started=time.perf_counter()
    prune_cache()
    response=PublicAnimalClient().query(kind,start_date,end_date,region=region,district=district,breed=breed,page_size=40,max_pages=1)
    encoder=ResNet18Encoder()
    detector=None
    if use_detection:
        from .enhancement import DogDetector
        detector=DogDetector()
    query=open_rgb(image)
    query_hash=pixel_hash(query)
    boxes=[]
    if detector:
        query,boxes=detector.crop(query)
        if query is None:
            return {**{k:v for k,v in response.items() if k!="records"},"scores":[],"unknown":True,"decision":"No dog detected. Review the photo/crop; no identity match is asserted.","detections":[],"indexed_images":0,"download_failures":0}
    vector=encoder.encode([query])[0]
    matches=[]; failures=0; indexed=0
    cache=DEFAULT_CACHE/"embeddings";cache.mkdir(parents=True,exist_ok=True)
    for old in cache.glob("*.npy"):
        if not old.is_symlink() and time.time()-old.stat().st_mtime>7*86400:old.unlink()
    for record in response["records"]:
        if time.perf_counter()-started>75:break
        best=None
        for url in record["images"][:2]:
            if time.perf_counter()-started>75:break
            try:
                path=download_public_image(url,timeout=5)
                photo=open_rgb(path)
                if pixel_hash(photo)==query_hash:continue
                cache_id=hashlib.sha256((path.name+str(path.stat().st_mtime_ns)+f":resnet18-crop-{bool(detector)}-v1").encode()).hexdigest()
                target=cache/(cache_id+".npy")
                if target.exists():features=np.load(target,allow_pickle=False)
                else:
                    if detector:
                        photo,_=detector.crop(photo)
                        if photo is None:continue
                    features=encoder.encode([photo])[0]
                    np.save(target,features,allow_pickle=False)
                indexed+=1
                score=float(vector@features)
                if best is None or score>best["similarity"]:
                    best={**record,"similarity":round(score,6),"image":f"/api/public/images/{path.name}","label":record.get("notice_number") or record.get("breed") or "Official notice"}
            except (PublicAPIError,ValueError,OSError):failures+=1
        if best is not None:matches.append(best)
    matches.sort(key=lambda x:-x["similarity"])
    scores=[m for m in matches if m["similarity"]>=min_similarity][:top_k]
    return {**{k:v for k,v in response.items() if k!="records"},"model":{"name":"ResNet18 ImageNet V1"+(" + COCO SSDLite dog crop" if detector else " / reviewed crop"),"status":"live","score_is_probability":False},"scores":scores,"unknown":not bool(scores),"decision":"Candidates require human confirmation. A cutoff is not a calibrated identity decision." if scores else "No candidate passed the user cutoff in the fetched subset. The dog may be absent or photos may be unsuitable.","min_similarity":min_similarity,"cutoff_calibrated":False,"detections":boxes,"indexed_images":indexed,"download_failures":failures,"index_budget_note":"At most 40 notices, 2 photos each and a 75-second processing budget; metadata coverage differs from successfully indexed photos.","elapsed_seconds":round(time.perf_counter()-started,3)}
