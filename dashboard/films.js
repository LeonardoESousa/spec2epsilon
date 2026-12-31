// The same paired draws are used for every film and every redraw of a fit.
const N_DRAWS=10000
function fitStats(points,f){
 const mean=sum(points,r=>r.x)/points.length
 const spread=sum(points,r=>(r.x-mean)**2)
 const variance=sum(points,r=>(r.energy-f.E_vac+f.chi*r.x)**2)/(points.length-2)
 const slopeSD=Math.sqrt(variance/spread),centerSD=Math.sqrt(variance/points.length)
 // The model is E_vac - chi*x. NEMO orders its matrix as (chi, E_vac).
 const a=variance/spread,b=mean*a,d=variance/points.length+mean*b
 return {mean,variance,slopeSD,centerSD,interceptSD:Math.sqrt(d),cov:[[a,b],[b,d]]}
}
function fitDraws(points,f){
 const {mean,slopeSD,centerSD}=fitStats(points,f)
 let seed=81237
 const uniform=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)+0.5)/4294967296
 // Centering x makes the two Gaussian coefficients independent. Transform
 // back to E_vac so cov(chi,E_vac) = mean(x) * var(chi).
 const pairs=Array.from({length:N_DRAWS},()=>{
  const radius=Math.sqrt(-2*Math.log(uniform())),angle=2*Math.PI*uniform()
  const delta=slopeSD*radius*Math.cos(angle)
  return [f.chi+delta,f.E_vac+mean*delta+centerSD*radius*Math.sin(angle)]
 })
 return {pairs,slopeSD}
}
// Common random numbers keep sensitivity comparisons paired across settings.
const filmNoise={meV:10,n:0.02}
function noisePanel(){
 return '<details><summary>Prediction uncertainty · σE '+filmNoise.meV+' meV · σn '+filmNoise.n+'</summary>'+
 '<p>Illustrative standard deviations for all film peaks and indices. Adjust to your experiment. Zero removes that extra error. Fit covariance and residual prediction scatter remain.</p>'+
 '<div class="flex"><label>Peak σ (meV) <input id="peakSD" type="number" min="0" required step="any" value="'+filmNoise.meV+'"></label><label>Index σ <input id="indexSD" type="number" min="0" required step="any" value="'+filmNoise.n+'"></label><button id="applyNoise">Apply</button></div></details>'
}
function bindNoise(refresh){
 $('applyNoise').onclick=()=>{
  const a=$('peakSD'),b=$('indexSD')
  if(!a.reportValidity()||!b.reportValidity())return
  filmNoise.meV=a.valueAsNumber
  filmNoise.n=b.valueAsNumber
  $('applyNoise').closest('details').querySelector('summary').textContent='Prediction uncertainty · σE '+filmNoise.meV+' meV · σn '+filmNoise.n
  refresh()
 }
}
const noiseDraws=(()=>{
 let seed=127813
 const uniform=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)+0.5)/4294967296
 return Array.from({length:N_DRAWS},()=>{
  const d=Math.sqrt(-2*Math.log(uniform())),t=2*Math.PI*uniform()
  return [d*Math.cos(t),d*Math.sin(t)]
 })
})()
const optical=n=>(n*n-1)/(n*n+1)
function predictFilm(pairs,energy,nr,residual=0){
 const values=[],sigma=Math.hypot(residual,filmNoise.meV/1000)
 for(let i=0;i<pairs.length;i++){
  const [chi,evac]=pairs[i],[z,u]=noiseDraws[i],n=nr+filmNoise.n*u
  if(chi<=0||n<1)continue
  const opt=optical(n),w=((evac-energy-sigma*z)/chi+opt)/2
  if(w>=opt&&w<1)values.push((1+w)/(1-w))
 }
 return filmQuantiles(values,pairs.length)
}
function filmQuantiles(values,total){
 values.sort((a,b)=>a-b)
 const quantile=q=>{
  if(!values.length)return null
  const i=q*(values.length-1),lo=Math.floor(i)
  return values[lo]+(i-lo)*(values[Math.ceil(i)]-values[lo])
 }
 return {epsilon:quantile(.5),p16:quantile(.16),p84:quantile(.84),
         rejected_pct:100*(total-values.length)/total,accepted:values.length}
}
function csvLines(text){
 const lines=text.replace(/^\uFEFF/,'').split(/\r?\n/).filter(s=>s.trim()&&!s.trim().startsWith('#'))
 if(lines.length<2)throw Error('Include a header and at least one row.')
 return lines.map(line=>{
  const cells=[]
  let current='',quoted=false
  for(let i=0;i<line.length;i++){
   const ch=line[i]
   if(ch==='"'&&quoted&&line[i+1]==='"'){current+='"';i++}
   else if(ch==='"')quoted=!quoted
   else if(ch===','&&!quoted){cells.push(current.trim());current=''}
   else current+=ch
  }
  if(quoted)throw Error('Unclosed quote in CSV.')
  cells.push(current.trim())
  return cells
 })
}
const blankFilm=()=>({name:'',peak:'',unit:'nm',nr:''})
const demoFilms=()=>['575','600','620'].map((peak,i)=>({name:['Zeonex','mCP','DPEPO'][i],peak,unit:'nm',nr:'1.40'}))
let films=demoFilms(),exampleFilms=true,importedFrom=null
function parseFilms(text){
 const [head,...rows]=csvLines(text)
 const keys=head.map(x=>x.toLowerCase()),name=keys.findIndex(k=>['film','solvent','name'].includes(k))
 const nr=keys.indexOf('nr'),peak=keys.findIndex(k=>['peak','nm','ev','emission','emission_nm','emission_ev'].includes(k))
 if(Math.min(name,nr,peak)<0)throw Error('Use columns Film, nm, nr or Film, eV, nr.')
 return rows.map(row=>{
  if(row.length!==keys.length)throw Error('Check the number of columns in each film row.')
  const unit=keys.includes('unit')?row[keys.indexOf('unit')].toLowerCase():keys[peak].split('_').pop()
  if(!['ev','nm','peak','emission'].includes(unit))throw Error('Use nm or eV.')
  return {name:row[name],nr:row[nr],peak:row[peak],unit:unit==='ev'||(unit!=='nm'&&+row[peak]<=100)?'eV':'nm'}
 })
}
function calibration(text,filmTargets=null,longWave=false){
 const [head,...rows]=csvLines(text),keys=head.map(k=>k.toLowerCase())
 const solvent=keys.indexOf('solvent'),eps=keys.indexOf('epsilon'),nr=keys.indexOf('nr')
 const peaks=keys.map((k,i)=>i).filter(i=>![solvent,eps,nr].includes(i))
 if(solvent<0||peaks.length!==1)throw Error('Use Solvent and one probe column, with optional epsilon and nr.')
 const idx=peaks[0],seen=new Set(),points=[],targets=[]
 for(const row of rows){
  // Preserve the two-column shortcut for unquoted 1,4-Dioxane.
  if(keys.length===2&&solvent===0&&row.length>2)row.splice(0,row.length-1,row.slice(0,-1).join(','))
  if(row.length!==keys.length)throw Error('Check column counts. Quote solvent names containing commas.')
  const label=row[solvent],key=label.toLowerCase(),v=Number(row[idx])
  if(!label||!(v>0&&Number.isFinite(v)))throw Error('Check name and peak for '+(label||'unnamed row'))
  if(eps>=0&&!row[eps]){
   targets.push({name:label,nr:row[nr]||'',peak:row[idx],unit:v>100?'nm':'eV'})
   continue
  }
  const ref=refs.find(r=>[r.Solvent,...r.aliases.split('|')].some(s=>s.toLowerCase()===key))
  if(!ref)throw Error('Unknown reference solvent '+label)
  if(seen.has(ref.Solvent))throw Error('Repeated solvent '+ref.Solvent)
  seen.add(ref.Solvent)
  const e=eps>=0?Number(row[eps]):ref.epsilon,index=row[nr]?Number(row[nr]):longWave?(opticalData.get(ref.Solvent)?.n_inf??ref.nr):ref.nr
  if(!Number.isFinite(e)||!Number.isFinite(index)||e<1||index<1)throw Error('Check constants for '+label)
  const n=index**2
  points.push({infinite:longWave&&!row[nr]&&opticalData.has(ref.Solvent),probe:head[idx],solvent:ref.Solvent,epsilon:e,nr:index,x:2*(e-1)/(e+1)-(n-1)/(n+1),energy:v>100?1240/v:v})
 }
 if(filmTargets)filmTargets.push(...targets)
 else if(targets.length&&importedFrom!==text){films=targets;exampleFilms=false;importedFrom=text}
 return points
}
function filmPanel(p,f){
 const panel=$('films')
 const {pairs,slopeSD}=fitDraws(p,f)
 panel.innerHTML='<div class="flex"><h2>Film permittivity</h2><button id="filmDownload">Results CSV</button></div>'+
 noisePanel()+'<p id="filmHint"></p><div id="filmRows"></div><div class="filmActions"><button id="addFilm">+ Add film</button><button id="importFilm">Import CSV</button><input id="filmFile" type="file" accept=".csv" hidden><button id="filmTemplate">Template</button><button id="clearFilms">Clear</button></div>'+
 '<div id="filmError" role="alert"></div><details><summary>How ε and uncertainty are calculated</summary><p>For E in eV, w = [(Eᵥₐ꜀ − E)/χ + (nᵣ² − 1)/(nᵣ² + 1)]/2 and ε = (1 + w)/(1 − w). Wavelengths use E = 1240/λ. Characterization uses n = 1.</p><p>10,000 reproducible joint Gaussian draws of χ and Eᵥₐ꜀ propagate fit covariance. Keep nᵣ² ≤ ε with w &lt; 1. The median and 16th–84th percentiles are conditional on accepted draws. Include residual scatter and the selected film errors. Require positive χ and nᵣ ≥ 1. Rejection describes conditioning. Shared systematic errors remain unknown.</p><p>Import a CSV with Film, nm, nr or Film, eV, nr. Import replaces these rows. Calculations stay in your browser.</p></details>'
 const updateHint=()=>{$('filmHint').textContent=exampleFilms?'Illustrative films for the Nile Red example. Replace the peaks and refractive indices with your measurements.':'Enter each film’s peak and refractive index. Estimates update with the calibration.'}
 const renderRows=()=>{
  updateHint()
  $('filmRows').replaceChildren()
  films.forEach((film,i)=>{
   const card=document.createElement('div')
   card.className='film'
   card.innerHTML='<div class="filmInputs"><label>Film<input data-key="name" placeholder="Name"></label><label>Peak<input data-key="peak" inputmode="decimal" type="number" step="any" min="0"></label><label>Unit<select data-key="unit"><option>nm</option><option>eV</option></select></label><label>nᵣ<input data-key="nr" inputmode="decimal" type="number" min="1" step="any"></label><button aria-label="Remove film '+(i+1)+'">×</button></div><div class="prediction" aria-live="polite"></div>'
   $('filmRows').appendChild(card)
   const result=card.querySelector('.prediction')
   function update(){
    delete film.result
    const nr=Number(film.nr),v=Number(film.peak)
    if(!Number.isFinite(v)||!Number.isFinite(nr)||v<=0||nr<1){result.textContent='Enter a positive peak and nᵣ ≥ 1.';return}
    if(!(f.chi>0)){result.innerHTML=hint('Nonpositive χ');return}
    const energy=film.unit==='nm'?1240/v:v
    const r=predictFilm(pairs,energy,nr,Math.sqrt(fitStats(p,f).variance))
    film.result=r
    const warnings=[]
    if(!r.accepted)warnings.splice(0,warnings.length,'No physical samples')
    const x=(f.E_vac-energy)/f.chi
    if(x<Math.min(...p.map(v=>v.x))||x>Math.max(...p.map(v=>v.x)))warnings.push('Extrapolation')
    const opt=(nr**2-1)/(nr**2+1)
    if(x<opt||x+opt>=2)warnings.push('Direct inversion outside physical bounds')
    result.innerHTML='<div class="filmStats"><strong>ε '+fmt(r.epsilon,2)+'</strong><span>68% interval '+(r.accepted?fmt(r.p16,2)+' – '+fmt(r.p84,2):'—')+'</span><span>'+fmt(r.rejected_pct,2)+'% rejected</span>'+ (f.chi<=2*slopeSD?hint('Weak χ'):'')+'</div>'+(warnings.length?'<div class="caution">'+tips(warnings)+'</div>':'')
   }
   for(const input of card.querySelectorAll('[data-key]')){
    const key=input.dataset.key
    input.value=film[key]
    input.oninput=()=>{film[key]=input.value;exampleFilms=false;updateHint();if(key!=='name')update()}
   }
   card.querySelector('button').onclick=()=>{films.splice(i,1);renderRows()}
   update()
  })
 }
 $('addFilm').onclick=()=>{films.push(blankFilm());renderRows();$('filmRows').lastElementChild.querySelector('input').focus()}
 $('clearFilms').onclick=()=>{films=[blankFilm()];exampleFilms=false;renderRows()}
 $('importFilm').onclick=()=>$('filmFile').click()
 $('filmFile').onchange=async e=>{
  if(!e.target.files.length)return
  try{films=parseFilms(await e.target.files[0].text());exampleFilms=false;$('filmError').textContent='';renderRows()}
  catch(error){$('filmError').textContent=error.message}
  e.target.value=''
 }
 $('filmTemplate').onclick=()=>csv([{Film:'Example',nm:575,nr:1.4}],'film_template')
 $('filmDownload').onclick=()=>{
  const data=films.map((r,i)=>({film:r.name||'Film '+(i+1),peak:r.peak,unit:r.unit,nr:r.nr,
    epsilon:r.result?.epsilon,p16:r.result?.p16,p84:r.result?.p84,rejected_pct:r.result?.rejected_pct,
    peak_sd_meV:filmNoise.meV,index_sd:filmNoise.n,weak:f.chi<=2*slopeSD,accepted:r.result?.accepted,chi_eV:f.chi,E_vac_eV:f.E_vac,calibration:p.map(z=>z.solvent).join(' | ')}))
  if(data.length)csv(data,'film_predictions')
 }
 bindNoise(renderRows)
 renderRows()
}

// Host and composition are curated separately from the calibration solvent names.
function combinedExample(names){
 const rows=new Map()
 for(const name of names){
  const series=raw.find(r=>r.host&&r.probe===name).series
  const solutions=runs[0].p.filter(r=>r.series===series)
  for(const r of [...solutions,...raw.filter(r=>r.series===series&&r.host)]){
   const key=r.host||r.solvent
   if(!rows.has(key))rows.set(key,{Solvent:key,epsilon:r.epsilon,nr:r.nr,...Object.fromEntries(names.map(n=>[n,'']))})
   rows.get(key)[name]=r.peak
  }
 }
 return [...rows.values()]
}
function readComparison(text){
 const [head,...rows]=csvLines(text)
 if(head.slice(0,3).join(',').toLowerCase()!=='solvent,epsilon,nr'||head.length<4||
    rows.some(row=>row.length!==head.length))throw Error('Use Solvent,epsilon,nr and one column per probe. Quote names containing commas.')
 const names=head.slice(3)
 if(new Set(names.map(n=>n.toLowerCase())).size!==names.length||names.includes(''))throw Error('Provide unique probe names.')
 const quote=v=>'"'+v.replaceAll('"','""')+'"'
 const groups=[]
 names.forEach((name,i)=>{
  const data=rows.filter(row=>row[i+3])
  if(!data.some(row=>!row[1]))return
  const targets=[]
  const points=calibration('Solvent,epsilon,nr,Probe\n'+data.map(r=>[...r.slice(0,3),r[i+3]].map(quote).join(',')).join('\n'),targets)
  for(const t of targets){
   if(!Number.isFinite(+t.nr)||+t.nr<1)throw Error('Supply film nᵣ for '+t.name)
   groups.push({host:t.name,probe:name,series:name,peak:+t.peak,nr:+t.nr,unit:t.unit,points})
  }
 })
 if(!groups.length)throw Error('Leave epsilon blank on film rows and provide at least one film peak.')
 return groups
}
function filmEstimates(groups,omit){
 return groups.map(t=>{
  const p=t.points.filter(r=>!omit.includes(r.solvent))
  const {host,probe,series,peak,unit,nr,probe_wt_pct,film_doi}=t
  const row={peak_sd_meV:filmNoise.meV,index_sd:filmNoise.n,cv_alpha:null,host,probe,series,peak,unit,nr,nr_doi:t.nr_doi||"",nr_wavelength_nm:t.nr_wavelength_nm||"",probe_wt_pct,film_doi,solvents:p.length,chi:null,E_vac:null,direct_epsilon:null,
   epsilon:null,p16:null,p84:null,rejected_pct:null,accepted:0,warning:''}
  Object.assign(row,{sample:t.Solvent||host,dye_mass_mg:t.dye_mass_mg,nr_origin:t.constants_origin||'Input or deposit',alpha:null,alpha_error:null,weak:false,source_table:t.source_table||'',band:t.band||'',peak_method:t.peak_method||'',approx_peak_uncertainty:t.approx_peak_uncertainty||'',review_flag:t.review_flag||'',exclude_reason:t.exclude_reason||''})
  if(row.exclude_reason)return {...row,warning:'Diagnostic only'}
  if(!(nr>=1&&Number.isFinite(nr)))return {...row,warning:'Missing nᵣ'+(p.length<3?' · Insufficient calibration':'')}
  if(p.length<3||Math.max(...p.map(r=>r.x))-Math.min(...p.map(r=>r.x))<1e-10)
   return {...row,warning:'Insufficient calibration'}
  const f=fit(p)
  if(!(f.chi>0))return {...row,warning:'Nonpositive χ'}
  const {pairs,slopeSD}=fitDraws(p,f),energy=unit==='nm'?1240/peak:peak
  const result=predictFilm(pairs,energy,nr,Math.sqrt(fitStats(p,f).variance)),x=(f.E_vac-energy)/f.chi
  const warnings=[]
  if(!result.accepted)warnings.push('No physical samples')
  if(x<Math.min(...p.map(r=>r.x))||x>Math.max(...p.map(r=>r.x)))warnings.push('Extrapolation')
  const w=(x+(nr**2-1)/(nr**2+1))/2
  const direct_epsilon=w<1?(1+w)/(1-w):null
  if(direct_epsilon===null||direct_epsilon<nr**2)warnings.push('Direct inversion outside physical bounds')
  const {alpha_error,cv_alpha}=alphaError(p,f,x)
  if(!alpha_error)warnings.push('No validation')
  return {...row,...result,alpha:w,alpha_error,cv_alpha,weak:f.chi<=2*slopeSD,direct_epsilon,chi:f.chi,E_vac:f.E_vac,warning:warnings.join(' · ')}
 })
}
let privateFilms=[]
function filmAtlas(){
 const published=raw.filter(t=>t.host).map(t=>({...t,points:run.p.filter(r=>r.series===t.series)}))
 panel.innerHTML='<div class="flex"><h2>One host, different probes</h2><button id="fxCSV">Results CSV</button></div>'+
 '<p>Each probe uses its own solution fit. Select a host to compare the inferred ε and central 68% intervals after physical filtering. Direct ε uses the fitted coefficients before filtering. Differences can also reflect loading, preparation, local interactions or the assumed nᵣ.</p>'+
 '<div class="flex"><label>Data <select id="fxSource"><option>Published films</option><option>My CSV</option></select></label><label>Host <select id="fxHost"></select></label><label><input id="fxAll" type="checkbox"> Include all calibration solvents</label></div>'+
 noisePanel()+'<label id="fxIndexLabel">Optical inputs <select id="fxIndexMode"><option>Visible · films at 632.8 nm</option><option>Original atlas values</option><option>n∞ · films and solvents</option><option>n∞ · films only</option><option>n∞ · solvents only</option></select></label> <label>Override nᵣ <input type="number" step="any" min="1" inputmode="decimal" id="fxNr" placeholder="As listed"></label><div id="fxOptical"></div><p id="fxNote"></p><div id="fxResults"></div><h2>Compare your own probes</h2><p>Use one CSV with Solvent, epsilon, nr and a column per probe. Leave epsilon blank for films. Leave missing peaks empty. Use distinct host names for different compositions. Peaks above 100 are nm, others eV. Your data stay in this browser.</p>'+
 '<button id="fxExample">Combined CSV example</button> <input type="file" id="fxUpload" accept=".csv"><div id="fxError" role="alert"></div>'+
 '<details><summary>Method and sources</summary><p>Use the same 10,000 paired draws per calibration as Characterization. Intervals include fit covariance, residual scatter and independent Gaussian film errors. Retain χ &gt; 0, nᵣ ≥ 1 and ε ≥ the sampled nᵣ². Rejection and weak χ are diagnostics. Compare interval widths for precision and held-out α errors for prediction quality. For multiple probes we pool direct α by inverse prediction variance with between-probe scatter, then condition once with shared index uncertainty. A single validated probe uses its own conditional median. Weighting requires four calibration solvents, positive holdout slopes and physical draws. Shared model biases are outside the intervals. Diagnostic rows remain visible but never enter inversion or weighting, even with a common refractive index. The range is approximate and omits shared biases. The solvent constants menu applies to published data. Uploaded constants are used as supplied.</p><p>PS is polystyrene. CA is camphoric anhydride by mass. The original indices remain selectable. The literature option uses measured host indices at 632.8 nm. An override takes priority for the selected host. Loading and original film DOIs are listed below. Illustrative Nile Red rows and cellular measurements are excluded.</p></details>'
 const source=$('fxSource'),host=$('fxHost'),out=$('fxResults')
 // Changing the optical display mode leaves all benchmark columns unchanged.
 const benchmarkCache=new Map()
 function comparisonFor(selected,omit){
  const key=JSON.stringify([omit,filmNoise.meV,filmNoise.n])
  if(!benchmarkCache.has(key))benchmarkCache.set(key,indexBenchmark(selected,omit))
  return benchmarkCache.get(key)
 }
 function redraw(){
  const local=source.selectedIndex===1
  $('fxNr').disabled=!host.value
  $('fxIndexLabel').hidden=local
  $('fxOptical').replaceChildren()
  $('fxNote').textContent=''
  const selected=(local?privateFilms:published).filter(t=>!host.value||host.value===t.host)
  $('fxCSV').disabled=!selected.length
  if(!selected.length){out.textContent='Choose a combined CSV below.';return}
  const field=$('fxNr'),index=field.valueAsNumber
  field.disabled=!host.value
  if(field.validity.badInput||field.value&&!(index>=1)){$('fxCSV').disabled=true;out.textContent='Supply nᵣ ≥ 1.';return}
  $('fxNote').textContent=local?'User measurements.':({'PMMA':'Different preparations. Nile Red varies by PMMA grade and casting solvent. DCJTB samples are solar concentrators. The 555 → 561 nm red shift as dye mass rises from 2.08 to 8.33 mg merits a concentration check.','DPEPO':'The NBN probes have three or fewer usable solution peaks each. SiAz has a separate calibration.','Zeonex':'The optical benchmark uses E48R and the electrical benchmark uses RS420. NBN peaks are prompt fluorescence with at most three usable solution points per probe.'}[host.value]||'')
  const override=host.value&&field.value?index:null
  const choice=local?1:$('fxIndexMode').selectedIndex
  const mode=choice!==1
  const omit=$('fxAll').checked?[]:run.omit
  const trials=selected.map(t=>opticalTrial(t,choice,override))
  const results=filmEstimates(trials,omit)
  results.forEach((r,i)=>{r.solvents_n_inf=trials[i].points.filter(p=>p.infinite&&!omit.includes(p.solvent)).length})

  const proxy=mode&&override==null&&(!host.value||host.value.startsWith('PS + '))
  $('fxOptical').innerHTML=local?'':(proxy?'<p>PS blends use pure PS as a proxy. No separate nᵣ was verified for each camphoric anhydride loading. <a target="_blank" rel="noopener" href="https://doi.org/10.1063/1.4799338">Blend context</a></p>':'')+
    dispersionNote(trials,choice,omit)+indexSources(host.value)+(!host.value?comparisonFor(selected,omit):'')
  if($('fxDisp'))$('fxDisp').onclick=()=>csv(dispersion,'dispersion')
  if($('fxIndexCSV'))$('fxIndexCSV').onclick=()=>csv(filmIndices.filter(r=>!host.value||r===hostIndex(host.value)),'film_indices')
  for(const r of results){
   const repeats=results.filter(t=>!t.exclude_reason&&t.host===r.host&&t.probe===r.probe)
   const loaded=repeats.filter(t=>t.dye_mass_mg>0).sort((a,b)=>a.dye_mass_mg-b.dye_mass_mg)
   const shift=loaded.length>1&&loaded.at(-1).peak>loaded[0].peak
   if(!r.exclude_reason&&repeats.length>1)r.warning=[r.warning,shift?'Loading shift':'Preparation sensitivity'].filter(Boolean).join(' · ')
  }
  const summary=host.value?summaryCard(results):''
  const rows=results.filter(r=>r.epsilon!=null)
  const distinct=new Set(rows.map(r=>r.probe)).size
  const spread=Math.max(...rows.map(r=>r.epsilon))-Math.min(...rows.map(r=>r.epsilon))
  const message=!host.value?'Select a host to inspect weights and individual results. Each composition is separate.':distinct>1?distinct+' probes · spread across filtered film medians Δε = '+fmt(spread,2):'Single probes are labeled separately from multi-probe estimates.'
  out.innerHTML=filmComparison(results,host.value,local)+summary+'<div class="why data">'+message+'</div>'+results.map(r=>
   '<div class="film"><div class="filmStats"><strong>'+esc(r.host)+' · '+esc(r.probe)+'</strong><strong>ε '+fmt(r.epsilon,2)+'</strong><span>68% interval '+fmt(r.p16,2)+' – '+fmt(r.p84,2)+'</span></div>'+
   '<div>Direct ε '+fmt(r.direct_epsilon,2)+' · nominal nᵣ² '+fmt(r.nr==null?null:r.nr**2,3)+'</div>'+
   '<small>'+esc(r.sample)+' · '+fmt(r.peak, r.unit==='nm'?1:3)+' '+r.unit+' · nᵣ '+(r.nr??'—')+' · '+(r.dye_mass_mg?r.dye_mass_mg+' mg · ':'')+(r.probe_wt_pct!=null?r.probe_wt_pct+' wt% · ':'')+r.solvents+' solvents · '+fmt(r.rejected_pct,2)+'% rejected · held-out α RMSE '+fmt(r.cv_alpha,3)+'</small>'+(r.weak?hint('Weak χ'):'')+
   (r.warning?'<div class="caution">'+tips(r.warning.split(' · '))+'</div>':'')+
   (r.exclude_reason?'<small>'+esc(r.exclude_reason)+'</small>':'')+(r.review_flag?'<small>'+esc(r.review_flag)+'</small>':'')+'</div>').join('')+
   table(['Probe','Host','χ (eV)','Eᵥₐ꜀ (eV)','Film DOI'],results.map(r=>[r.probe,r.host,fmt(r.chi,3),fmt(r.E_vac,3),r.film_doi||'User data']))
  if($('fxReferences'))$('fxReferences').onclick=()=>csv(filmReferences.filter(r=>!host.value||r.host===host.value),'measured_permittivity')
  $('fxCSV').onclick=()=>csv(results,'film_comparison')
 }
 function reload(){
  $('fxNr').value=''
  const groups=source.selectedIndex?privateFilms:published
  const hosts=[...new Set(groups.map(t=>t.host))]
  host.replaceChildren(new Option('All hosts',''),...hosts.map(h=>new Option(h,h)))
  if(source.selectedIndex)host.value=hosts.find(h=>new Set(groups.filter(t=>t.host===h).map(t=>t.probe)).size>1)||''
  redraw()
 }
 $('fxExample').onclick=()=>csv(combinedExample(['1-Mes','DCM2']),'combined_probes')
 $('fxUpload').onchange=async e=>{
  if(!e.target.files.length)return
  try{privateFilms=readComparison(await e.target.files[0].text());source.selectedIndex=1;reload();$('fxError').textContent=''}
  catch(err){$('fxError').textContent=err.message}
  e.target.value=''
 }
 source.onchange=reload
 $('fxIndexMode').onchange=host.onchange=()=>{$('fxNr').value='';redraw()}
 bindNoise(redraw)
 $('fxNr').oninput=$('fxAll').onchange=redraw
 reload()
}
