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
function indexBenchmark(groups,omit){
 const scores=[]
 for(const name of new Set(filmReferences.map(r=>r.host))){
  const refs=filmReferences.filter(r=>r.host===name)
  const target=sum(refs,r=>r.epsilon)/refs.length
  const trials=groups.filter(r=>r.host===name&&!r.exclude_reason)
  const values=[1,0,3,4,2].map(mode=>consensus(filmEstimates(trials.map(t=>opticalTrial(t,mode,null)),omit)).value)
  // Same optical specimen / axis at both wavelengths isolates film dispersion.
  const at632=opticalData.get(name)?.fit_632nm
  const control=at632?consensus(filmEstimates(trials.map(t=>withIndex(t,true,at632)),omit)).value:null
  scores.push({name,target,values,control})
 }
 const matched=scores.filter(r=>r.values.every(Number.isFinite))
 const mae=i=>sum(matched,r=>Math.abs(r.values[i]-r.target))/matched.length
 const same=matched.filter(r=>Number.isFinite(r.control))
 const controlMAE=fn=>fmt(sum(same,r=>Math.abs(fn(r)-r.target))/same.length,3)
 const labels=['Original','Visible','Film n∞','Solvent n∞','Both n∞']
 return '<details id="fxBenchmark"><summary>How do the indices affect agreement?</summary>'+
 (matched.length?'<p>Mean absolute error across '+matched.length+' comparable hosts. Visible <strong>'+fmt(mae(1),3)+'</strong> → both n∞ <strong>'+fmt(mae(4),3)+'</strong>.</p>':'')+
 table(['Inputs',...scores.map(r=>r.name),'MAE'],[['Measured',...scores.map(r=>fmt(r.target,2)),'—'],...labels.map((label,i)=>[label,...scores.map(r=>Number.isFinite(r.values[i])?fmt(r.values[i],3):'—'),matched.length?fmt(mae(i),3):'—'])])+
 (same.length?'<p><strong>Same optical curves</strong> · For '+same.map(r=>r.name).join(', ')+', starting at 632.8 nm on the same curves gives MAE '+controlMAE(r=>r.control)+' → '+controlMAE(r=>r.values[2])+' with film extrapolation → '+controlMAE(r=>r.values[4])+' with both. This separates the change of optical source and axis from dispersion.</p>':'')+
 '<p>Each host counts once. CBP uses the mean of two measurements. A dash means no valid pooled prediction. Only hosts valid in every row enter MAE. Original uses deposited film indices. Visible uses 632.8 nm. Solvent selections and exclusions stay fixed. Missing dispersion retains the selected input.</p></details>'
}
