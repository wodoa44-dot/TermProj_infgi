/* Browser-native MobileNetV1 (alpha 0.25) retrieval. No server, account or CDN.
 * General visual embeddings are candidate scores, never identity probabilities.
 * TensorFlow.js/Google model sources and licenses: browser-model/provenance.json.
 */
(function (root) {
  "use strict";
  let encoderPromise;
  let galleryPromise;
  const normalize = values => {
    const norm = Math.hypot(...values) || 1;
    return Array.from(values, x => x / norm);
  };
  async function model() {
    if (!root.tf) throw new Error("Bundled TensorFlow.js runtime did not load.");
    if (!encoderPromise) encoderPromise = (async () => {
      // Match the measured pure-JS CPU backend across browsers and GPUs.
      await tf.setBackend("cpu");
      await tf.ready();
      const embedded = root.FIELDWORK_BROWSER_MODEL;
      let base;
      if (embedded) {
        const bytes = Uint8Array.from(atob(embedded.weights), x => x.charCodeAt(0));
        base = await tf.loadLayersModel(tf.io.fromMemory({modelTopology: embedded.topology,
          weightSpecs: embedded.specs, weightData: bytes.buffer}));
      } else base = await tf.loadLayersModel("browser-model/model.json");
      const features = tf.model({inputs: base.inputs, outputs: base.getLayer("global_average_pooling2d_1").output});
      return features;
    })().catch(error => {encoderPromise = null; throw error;});
    return encoderPromise;
  }
  async function embed(image) {
    const encoder = await model();
    let input = image;
    if (typeof document !== "undefined" && !(image instanceof tf.Tensor) && image.naturalWidth) {
      // HTMLImageElement.width/height can reflect CSS, distorting fromPixels.
      const canvas=document.createElement("canvas");
      canvas.width=image.naturalWidth;canvas.height=image.naturalHeight;
      canvas.getContext("2d",{willReadFrequently:true}).drawImage(image,0,0);
      input=canvas;
    }
    const tensor = tf.tidy(() => {
      const pixels = input instanceof tf.Tensor ? input : tf.browser.fromPixels(input);
      const resized = tf.image.resizeBilinear(pixels.toFloat(), [224, 224], false);
      return encoder.predict(resized.div(127.5).sub(1).expandDims(0)).flatten();
    });
    try { return normalize(await tensor.data()); } finally { tensor.dispose(); }
  }
  async function gallery() {
    if (!galleryPromise) galleryPromise = root.FIELDWORK_BROWSER_GALLERY ? Promise.resolve(root.FIELDWORK_BROWSER_GALLERY) :
      fetch("data/browser_dog_gallery.json").then(response => {
        if (!response.ok) throw new Error("Bundled browser gallery is unavailable.");
        return response.json();
      });
    return galleryPromise;
  }
  async function search(image, topK = 5, excludedId = null) {
    const [vector, data] = await Promise.all([embed(image), gallery()]);
    const seen = new Set();
    const ordered = data.gallery.map(record => ({...record,
      similarity: record.embedding.reduce((sum, value, i) => sum + value * vector[i], 0)}))
      .sort((a,b) => b.similarity-a.similarity);
    const ranked=[];
    const queryPixels=typeof document!=="undefined"&&image.naturalWidth ? decodedPixels(image) : null;
    for(const record of ordered){
      if(record.id===excludedId||seen.has(record.identity))continue;
      if(queryPixels&&await samePixels(queryPixels,record.image))continue;
      seen.add(record.identity);ranked.push(record);
      if(ranked.length>=Math.min(50,Math.max(1,topK)))break;
    }
    return {model: {name: data.model, status: "browser_live", score_type: "cosine_similarity_not_probability"},
      scores: ranked.map(({embedding, ...record}) => record),
      warning: "Research photos only; no current shelter notices. Human review and no-match remain necessary.",
      no_match_calibrated: false};
  }
  function decodedPixels(image){const c=document.createElement("canvas");c.width=image.naturalWidth;c.height=image.naturalHeight;c.getContext("2d",{willReadFrequently:true}).drawImage(image,0,0);return {width:c.width,height:c.height,data:c.getContext("2d").getImageData(0,0,c.width,c.height).data};}
  async function samePixels(query,source){try{const photo=await new Promise((resolve,reject)=>{const i=new Image();i.onload=()=>resolve(i);i.onerror=reject;i.src=source;});if(photo.naturalWidth!==query.width||photo.naturalHeight!==query.height)return false;const target=decodedPixels(photo).data;return target.length===query.data.length&&target.every((v,i)=>v===query.data[i]);}catch{return false;}}
  root.BrowserDog = {model, embed, gallery, search, normalize};
  if (typeof module !== "undefined") module.exports = root.BrowserDog;
})(typeof window === "undefined" ? globalThis : window);
