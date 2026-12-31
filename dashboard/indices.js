// Only registered published materials use this lookup. Uploaded values are independent.
function hostIndex(host){
 const base=/^PS \+ [\d.]+% CA$/.test(host)?'PS':host
 return filmIndices.find(r=>r.host===base)
}
function withIndex(t,literature,override){
 if(t.exclude_reason)return t
 if(override!=null)return {...t,nr:override,constants_origin:'User override'}
 const ref=literature&&hostIndex(t.host)
 if(!ref)return t
 return {...t,nr:Number(ref.nr),nr_doi:ref.doi,nr_wavelength_nm:ref.wavelength_nm,
  constants_origin:(ref.host===t.host?'Host reference · ':'Pure PS proxy · ')+ref.material}
}
function indexSources(host){
 const list=host?filmIndices.filter(r=>r===hostIndex(host)):filmIndices
 if(!list.length)return '<p>No matched optical reference. These controls are excluded from inversion.</p>'
 return '<details id="indexSources"><summary>Refractive indices and DOIs</summary><p>Visible reference values at a common wavelength. These indices describe reference materials, not the exact doped films. The uncertainties below describe the optical measurements and are not propagated.</p>'+
 list.map(r=>'<div class="fcCitation">'+esc(r.material)+' · nᵣ = '+r.nr+' ± '+r.reported_precision+' at '+r.wavelength_nm+' nm<br>'+esc(r.citation)+' · <a target="_blank" rel="noopener" href="https://doi.org/'+r.doi+'">'+r.doi+'</a> · <a target="_blank" rel="noopener" href="'+r.table_url+'">Table</a></div>').join('')+
 '<button id="fxIndexCSV">Indices CSV</button></details>'
}
function dispersionLink(name){
 const d=opticalData.get(name)
 return d?'<a target="_blank" rel="noopener" href="https://doi.org/'+d.doi+'">'+d.doi+'</a>':'—'
}
function opticalTrial(t,choice,override){
 const row=withIndex(t,choice!==1,override)
 if(t.exclude_reason||choice<2)return row
 const d=opticalData.get(hostIndex(t.host)?.host)
 const film=choice!==4&&override==null&&d?{nr:d.n_inf,nr_doi:d.doi,nr_wavelength_nm:'infinity',
  constants_origin:(t.host===d.name?'Electronic limit · ':'PS proxy · ')+d.source}:{}
 const points=choice===3?t.points:t.points.map(p=>{
  const nr=opticalData.get(p.solvent)?.n_inf
  if(!nr)return p
  return {...p,infinite:true,nr,x:2*(p.epsilon-1)/(p.epsilon+1)-(nr**2-1)/(nr**2+1)}
 })
 return {...row,...film,points}
}
function dispersionNote(trials,choice,omit){
 const names=new Set(trials.filter(t=>!t.exclude_reason).flatMap(t=>t.points.filter(p=>!omit.includes(p.solvent)).map(p=>p.solvent)))
 const missing=[...names].filter(s=>!opticalData.has(s))
 const hosts=new Set(trials.map(t=>hostIndex(t.host)?.host).filter(Boolean))
 return (choice===2||choice===4?'<p>Solvent n∞ available for '+(names.size-missing.length)+' of '+names.size+' selected solvents. '+(missing.length?'Retained input indices for '+missing.map(esc).join(', ')+'.':'')+'</p>':'')+
 '<details><summary>Electronic limit n∞ and sources</summary><p>We extrapolate the electronic response to infinite wavelength using transparent-region fits or UV oscillator strengths. Infrared and orientational contributions are excluded. CBP and TCTA use the perpendicular index. These curves come from different films than the visible references. Digitization, dispersion and sample uncertainty are outside the plotted intervals.</p>'+
 [...hosts].map(name=>{const d=opticalData.get(name);return d?'<p>'+name+' ≈ '+fmt(d.n_inf,3)+' · '+esc(d.source)+' · '+dispersionLink(name)+'</p>':''}).join('')+
 '<button id="fxDisp">Dispersion CSV with DOIs</button></details>'
}
function benchmarkRows(groups,omit){
 const scores=[]
 for(const name of new Set(filmReferences.map(r=>r.host))){
  const refs=filmReferences.filter(r=>r.host===name)
  const target=sum(refs,r=>r.epsilon)/refs.length
  const trials=groups.filter(r=>r.host===name&&!r.exclude_reason)
  const calculate=rows=>consensus(filmEstimates(rows,omit))
  const modes=[0,3,4,2,1].map(m=>calculate(trials.map(t=>opticalTrial(t,m,null))))
  const at632=opticalData.get(name)?.fit_632nm
  const control=at632?calculate(trials.map(t=>withIndex(t,true,at632))).value:null
  const first=modes[0]
  scores.push({name,target,control,count:first.probes.length,low:first.low,high:first.high,
   values:[first.direct,...modes.map(m=>m.value)]})
 }
 return scores
}
function indexBenchmark(groups,omit){
 const scores=benchmarkRows(groups,omit)
 const matched=scores.filter(r=>r.values.slice(0,5).every(Number.isFinite))
 const same=matched.filter(r=>Number.isFinite(r.control))
 const mae=(rows,fn)=>rows.length?fmt(sum(rows,r=>Math.abs(fn(r)-r.target))/rows.length,3):'—'
 const labels=['Direct visible','Visible','Film n∞','Solvent n∞','Both n∞','Original indices']
 const multi=matched.filter(r=>r.count>1)
 const err=(rows,i)=>mae(rows,r=>r.values[i])
 return '<details id="fxBenchmark"><summary>How do the indices affect agreement?</summary>'+
 '<p>Mean absolute error across '+matched.length+' matched hosts. Direct visible '+err(matched,0)+' → conditioned visible <strong>'+err(matched,1)+'</strong> → both n∞ <strong>'+err(matched,4)+'</strong>.</p>'+
 table(['Inputs',...scores.map(r=>r.name),'MAE'],[['Reference mean',...scores.map(r=>fmt(r.target,3)),'—'],
 ['Visible probes',...scores.map(r=>r.count),'—'],...labels.map((label,i)=>[label,...scores.map(r=>fmt(r.values[i],3)),matched.every(r=>Number.isFinite(r.values[i]))?err(matched,i):'—'])])+
 '<p>Visible through both n∞ for '+multi.length+' multi-probe hosts · '+err(multi,1)+' → '+err(multi,4)+'.</p>'+
 (same.length?'<p><strong>Same optical curves</strong> · For '+same.map(r=>r.name).join(', ')+', starting at 632.8 nm on the same curves gives MAE '+mae(same,r=>r.control)+' → '+err(same,2)+' with film extrapolation → '+err(same,4)+' with both.</p>':'')+
 '<p>Each host counts once. Reference values are arithmetic means across listed reports, including different frequencies and grades. TCTA is a blend proxy. The direct row uses the current weights before conditioning. Single probes use their own prediction draws. The MAE requires complete direct, visible and n∞ predictions. Original indices may be missing and do not determine inclusion. A dash means unavailable. Missing dispersion retains the input index.</p></details>'
}
