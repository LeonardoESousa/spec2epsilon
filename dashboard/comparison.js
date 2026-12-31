// Display references only. The estimator never reads this table.
function filmComparison(results, selected, local){
 const groups=[]
 for(const name of new Set(results.map(r=>r.host))){
  const all=results.filter(r=>r.host===name)
  if(!selected)consensus(all)
  const refs=local?[]:filmReferences.filter(r=>r.host===name)
  const weighted=all.find(r=>r.pooled_epsilon!=null)?.pooled_epsilon
  const pooled=all.some(r=>r.weight_pct>0)
  const rows=all.filter(r=>r.epsilon>0&&(r.weight_pct>0||(!pooled&&selected))).sort((a,b)=>a.epsilon-b.epsilon)
  if(rows.length||refs.length)groups.push({name,refs,weighted,pooled,rows})
 }
 if(!groups.length)return ''
 const values=groups.flatMap(g=>[g.weighted,...g.refs.map(r=>r.epsilon),...g.rows.flatMap(r=>[r.p16,r.p84])]).filter(v=>v>0&&Number.isFinite(v))
 const lo=Math.min(...values)*0.94,hi=Math.max(...values)*1.07
 const pos=v=>100*Math.log(v/lo)/Math.log(hi/lo)
 const ticks=[]
 for(let k=Math.floor(Math.log10(lo));k<=Math.floor(Math.log10(hi));k++){
  for(const a of [1,1.2,1.5,2,2.5,3,4,5,6,8]){
   const v=+(a*10**k).toPrecision(5)
   if(pos(v)>4&&pos(v)<96&&(!ticks.length||pos(v)-pos(ticks.at(-1))>=14))ticks.push(v)
  }
 }
 const mark=(x,cls,content='')=>'<span class="'+cls+'" style="left:'+pos(x)+'%">'+content+'</span>'
 const measured=r=>(r.approximate==='yes'?'≈ ':'')+fmt(r.epsilon,2)+(r.reported_uncertainty?' ± '+fmt(r.reported_uncertainty,2):'')
 const hasRefs=groups.some(g=>g.refs.length)
 let html='<div class="fc"><h2>Film permittivity by probe</h2><p>Dots show medians. Lines span the central 68% of accepted draws on a log scale. Each row is one preparation.</p>'+
 '<div class="fcKey"><span><i></i>Probe</span><span class="fcPool">Host estimate</span>'+
 (hasRefs?'<span class="fcRef">Measured ε</span>':'')+'</div>'
 if(hasRefs)html+='<p>Literature references are independent benchmarks. TCTA contains 5 mol% FIrpic. Frequency, host grade and dye loading can differ from the fluorescence samples. References do not affect the fit or weights.</p>'
 for(const {name,refs,weighted,pooled,rows} of groups){
  html+='<div class="fcGroup"><div class="fcHead"><h3>'+esc(name)+'</h3><span>'+(weighted?(rows[0]?.probe_count===1?'Single probe ε ':'Weighted ε ')+fmt(weighted,2):pooled?'Outside physical bounds':'No pooled estimate')+'</span>'+
   (refs.length?'<span class="fcPurple">Measured ε '+refs.map(measured).join(', ')+(name==='TCTA'?' (blend proxy)':'')+'</span>':'')+'</div>'
  if(rows.length){
   const optical=rows.find(r=>r.nr_doi)
   html+='<p>nᵣ '+[...new Set(rows.map(r=>r.nr))].join(', ')+(optical?(optical.nr_wavelength_nm==='infinity'?' · electronic limit':' at '+optical.nr_wavelength_nm+' nm')+' · <a href="https://doi.org/'+optical.nr_doi+'" target="_blank" rel="noopener">'+optical.nr_doi+'</a>':'')+'</p>'
   if(pooled&&!weighted)html+='<p class="fcFloor">The pooled result fails the physical bounds check. The dots show only accepted draws.</p>'
   const grid=ticks.map(x=>mark(x,'fcGrid')).join('')+refs.map(r=>mark(r.epsilon,'fcMeasured')).join('')+(weighted?mark(weighted,'fcWeighted'):'')
   html+='<div class="fcRow fcLabels"><div>Probe</div><div class="fcTrack">'+ticks.map(x=>mark(x,'fcTick',x)).join('')+'</div><span>Median</span><span>Rejected</span></div>'
   for(const r of rows){
    let label=r.probe
    if(r.dye_mass_mg)label+=' · '+r.dye_mass_mg+' mg'
    else if(r.probe_wt_pct!=null)label+=' · '+r.probe_wt_pct+' wt%'
    else if(r.sample!==name)label+=' · '+r.sample
    html+='<div class="fcRow"><div>'+esc(label)+'<span class="fcRange">'+fmt(r.p16,2)+' – '+fmt(r.p84,2)+'</span></div>'+
     '<div class="fcTrack" aria-hidden="true">'+grid+'<span class="fcInterval" style="left:'+pos(r.p16)+'%;width:'+(pos(r.p84)-pos(r.p16))+'%"></span>'+mark(r.epsilon,'fcDot')+'</div>'+
     '<span>'+fmt(r.epsilon,2)+'</span><span>'+fmt(r.rejected_pct,1)+'%</span></div>'
   }
   if(pooled)html+='<p>Only contributing rows are plotted. Repeated preparations share one probe weight.</p>'
   if(rows.some(r=>refs.some(t=>t.epsilon<r.nr**2)))html+='<p class="fcFloor">At least one measurement falls below the assumed nᵣ² floor ('+
    [...new Set(rows.map(r=>fmt(r.nr**2,3)))].join(', ')+'). Check the refractive index and sample grade before comparing.</p>'
  }
  for(const r of refs){
   const url=esc(r.source_url)
   html+='<div class="fcCitation"><span class="fcPurple">ε '+measured(r)+'</span> · '+esc(r.material)+' · '+esc(r.conditions)+'<br>'+esc(r.citation)+' · <a target="_blank" rel="noopener" href="'+url+'">'+esc(r.doi||'Thesis PDF')+'</a></div>'
  }
  html+='</div>'
 }
 return html+(hasRefs?'<button id="fxReferences">Literature CSV</button>':'')+'</div>'
}
