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
 return '<details id="indexSources"><summary>Refractive indices and DOIs</summary><p>We use one wavelength for comparison. These indices describe reference materials, not the exact doped films. The uncertainties below describe the optical measurements and are not propagated.</p>'+
 list.map(r=>'<div class="fcCitation">'+esc(r.material)+' · nᵣ = '+r.nr+' ± '+r.reported_precision+' at '+r.wavelength_nm+' nm<br>'+esc(r.citation)+' · <a target="_blank" rel="noopener" href="https://doi.org/'+r.doi+'">'+r.doi+'</a> · <a target="_blank" rel="noopener" href="'+r.table_url+'">Table</a></div>').join('')+
 '<button id="fxIndexCSV">Indices CSV</button></details>'
}
function indexBenchmark(groups,omit){
 const scores=[]
 for(const name of new Set(filmReferences.map(r=>r.host))){
  const refs=filmReferences.filter(r=>r.host===name)
  const target=sum(refs,r=>r.epsilon)/refs.length
  const trials=groups.filter(r=>r.host===name&&!r.exclude_reason)
  const [old,updated]=[false,true].map(mode=>consensus(filmEstimates(trials.map(t=>withIndex(t,mode,null)),omit)))
  scores.push({name,target,old:old.value,updated:updated.value,floor:updated.floor})
 }
 const matched=scores.filter(r=>r.old!=null&&r.updated!=null)
 const mae=key=>sum(matched,r=>Math.abs(r[key]-r.target))/matched.length
 return '<details id="fxBenchmark"><summary>How do the indices affect agreement?</summary>'+
 (matched.length?'<p>Mean absolute error across '+matched.length+' hosts with valid estimates in both runs changes from <strong>'+fmt(mae('old'),3)+'</strong> to <strong>'+fmt(mae('updated'),3)+'</strong>.</p>':'')+
 table(['Host','Measured ε','Original ε','New ε'],scores.map(r=>[r.name,fmt(r.target,2),fmt(r.old,3),fmt(r.updated,3)]))+
 '<p>Both runs use the selected solvent rules. Each host counts once. The two electrical CBP values are averaged. A dash means no valid pooled prediction. The score excludes those hosts.</p></details>'
}
