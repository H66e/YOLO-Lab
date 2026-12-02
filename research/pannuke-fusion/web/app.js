"use strict";
const $ = id => document.getElementById(id);
const types = ["炎症核", "上皮核"];
const form = $("form");
let current = null, defaults = null, selection = 0, busy = false, tuning = null;
const percent = n => n == null ? "—" : (n*100).toFixed(2)+"%";
const fixed = n => n == null ? "—" : n.toFixed(3);
const modelName = k => k === "head" ? "YOLOE 原始头" : "YOLOE + HyperACE";
function setStatus(message, error=false) {
  $("state").textContent=message; $("state").style.color=error?"#a83722":"";
}
async function api(url, options) {
  const response=await fetch(url,options);
  const result=await response.json();
  if(!response.ok) throw new Error(result.error || "请求失败");
  return result;
}
function values() {
  const result=Object.fromEntries(new FormData(form));
  for(const key of ["seed","bank","shots","confidence","mask_iou","nms_iou","max_det"]) result[key]=Number(result[key]);
  if ($("separate-confidence").checked) result.confidence_epithelial=Number(result.confidence_epithelial);
  else delete result.confidence_epithelial;
  return result;
}
function fillForm(p) {
  for(const [k,v] of Object.entries(p)) form.elements[k].value=v;
  $("separate-confidence").checked=Object.hasOwn(p,"confidence_epithelial");
  form.elements.confidence_epithelial.value=p.confidence_epithelial ?? p.confidence;
  $("epithelial-control").hidden=!$("separate-confidence").checked;
}
function delta(value, ref, auc=false) {
  if(value==null || ref==null) return "对照值不可用";
  const diff=(value-ref)*(auc?1:100);
  return "对照 "+(auc?fixed(ref):percent(ref))+" · "+(diff>=0?"+":"")+diff.toFixed(auc?3:2)+(auc?"":" pp");
}
function parametersText(p) {
  return modelName(p.model)+" · 种子 "+p.seed+" · 参考组 "+p.bank+" · "+p.shots+" 例";
}
async function tilePreview(){
  if(!current) return;
  const token=++selection;
  const base="/api/tile/"+current.id+"/"+$("tile").value;
  const tile=await api(base);
  if(token!==selection) return;
  $("panels").replaceChildren(...types.map((type,c)=>{
    const fig=document.createElement("figure"), img=document.createElement("img"), cap=document.createElement("figcaption"), detail=document.createElement("small");
    const stat=tile.classes[c];
    img.alt=type+"标注的匹配情况"; img.src=base+"/"+c+".png"; cap.textContent=type+"提示";
    detail.textContent="匹配 "+stat.tp+" / "+stat.gt+" 个标注核，输出 "+stat.detections+" 个掩码";
    cap.append(detail);fig.append(img,cap);return fig;
  }));
}
function render(result) {
  const priorTile=$("tile").value;
  current=result;
  const s=result.summary, r=result.baseline.summary;
  const metric=(title,value,foot)=>'<div class="metric"><span>'+title+'</span><b>'+value+'</b><small>'+foot+'</small></div>';
  $("metrics").innerHTML=types.map((t,c)=>metric(t+"召回率", percent(s.classes[c].recall),delta(s.classes[c].recall,r.classes[c].recall))).join("")+
    metric("切片内 AUROC",fixed(s.auc),delta(s.auc,r.auc,true)+" · "+s.eligible+" 张");
  $("baseline").textContent="同模型、种子和参考组对照：置信度 0.05，匹配与 NMS IoU 均为 0.50，上限 150，按概率差排序。AUROC 使用筛选前匹配的固定候选。";
  $("stages").innerHTML=[["全部候选","raw_rate"],["置信度筛选","gate_rate"],["NMS 后","final_rate"]].map(([label,key])=>
    '<div class="stage"><span>'+label+'</span><div>'+s.classes.map((v,c)=>'<div class="bar '+(c?"orange":"")+'"><div class="track"><div class="fill" style="width:'+v[key]*100+'%"></div></div>'+ (v[key]*100).toFixed(1)+'%</div>').join("")+'</div></div>').join("");
  $("performance").innerHTML=s.classes.map((v,c)=>'<tr><td>'+types[c]+'</td><td>'+v.detections.toLocaleString()+'</td><td>'+percent(v.precision)+'</td><td>'+percent(v.recall)+'</td><td>'+percent(v.f1)+'</td></tr>').join("");
  $("tile").replaceChildren(...result.tiles.map(k=>new Option(k,k)));
  if(result.tiles.includes(priorTile)) $("tile").value=priorTile;
  $("export").href="/api/run/"+result.id+"/export"; $("export").download="pannuke-"+result.id+".json"; $("export").hidden=false;
  setStatus(parametersText(result.parameters));
}
async function history() {
  const records=await api("/api/history");
  const body=$("history");
  body.replaceChildren(...records.map(rec=>{
    const p=rec.parameters, row=document.createElement("tr");
    for(const text of [modelName(p.model)+" / "+p.seed,"组 "+p.bank+" · "+p.shots+" 例",(p.confidence_epithelial===undefined?p.confidence:p.confidence+" / "+p.confidence_epithelial),p.mask_iou+" / "+p.nms_iou,p.max_det,p.ranking==="logit"?"Logit 差":"概率差",...rec.summary.classes.map(c=>percent(c.recall)+" / "+percent(c.f1)),fixed(rec.summary.auc)]) {
      const td=document.createElement("td");td.textContent=text;row.append(td);
    }
    const td=document.createElement("td"), button=document.createElement("button");button.textContent="载入";
    button.addEventListener("click",()=>{if(!busy){fillForm(p);execute("/api/run/"+rec.id);}});
    td.append(button);row.append(td);return row;
  }));
}
async function execute(url="/api/run"){
  if(busy) return;
  busy=true;
  const config=values();
  for(const field of form.elements) field.disabled=true;
  setStatus("正在评测 274 张切片…");
  try{
    const options=url==="/api/run"?{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(config)}:undefined;
    const result=await api(url,options);
    render(result);await Promise.all([tilePreview(),history()]);
  }catch(err){setStatus(err.message,true);}
  finally{busy=false;for(const field of form.elements) field.disabled=false;}
}
function renderTuning() {
  if(!tuning) return;
  const part=tuning.parts[$("tuning-split").value];
  const names={baseline:"原协议",user_strict:"导出阈值 · 严格匹配",shared:"共享置信度",per_type:"分类置信度"};
  $("tuning-table").replaceChildren(...Object.entries(tuning.policies).map(([key,policy])=>{
    const summary=part.estimates[key], row=document.createElement("tr");
    const pairs=summary.metrics.map(v=>percent(v[0])+" / "+percent(v[1]));
    for(const value of [names[key],policy.confidence.join(" / "),policy.nms_iou,...pairs,summary.groups_improving_all+" / 6"]) {
      const td=document.createElement("td");td.textContent=value;row.append(td);
    }
    const cell=document.createElement("td"),button=document.createElement("button");
    button.type="button";button.className="preset";button.textContent="载入并运行";
    button.onclick=()=>{if(busy)return;const previous=values();
      const p={...defaults,model:"hyperace",seed:previous.seed,bank:previous.bank,shots:3,confidence:policy.confidence[0],nms_iou:policy.nms_iou};
      if(policy.confidence[1]!==p.confidence)p.confidence_epithelial=policy.confidence[1];
      fillForm(p);execute();
    };
    cell.append(button);row.append(cell);return row;
  }));
  const lines=["shared","per_type"].map(k=>names[k]+(part.estimates[k].positive_all?"四项平均读数均提高":"四项平均读数未全部提高"));
  $("tuning-status").textContent=lines.join("；")+"。载入会评测下方所选的单个种子和参考组。";
}
$("tuning-split").addEventListener("change",renderTuning);
$("separate-confidence").addEventListener("change",()=>{
  $("epithelial-control").hidden=!$("separate-confidence").checked;
});
form.addEventListener("submit",event=>{event.preventDefault();execute();});
form.addEventListener("input",()=>setStatus("参数已修改，运行后更新结果"));
$("reset").addEventListener("click",()=>{
  if(!defaults) return;
  const p=values();fillForm({...defaults,model:p.model,seed:p.seed,bank:p.bank,shots:p.shots});setStatus("已恢复对照参数，运行后更新结果");
});
$("tile").addEventListener("change",()=>tilePreview().catch(err=>setStatus(err.message,true)));
(async()=>{try{defaults=await api("/api/defaults");fillForm(defaults);await execute();tuning=await api("/api/tuning");if(tuning){$("tuning").hidden=false;renderTuning();}}catch(err){setStatus(err.message,true);}})();
