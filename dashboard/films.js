// The same paired draws are used for every film and every redraw of a fit.
const N_DRAWS=10000
function fitDraws(points,f){
 const mean=sum(points,r=>r.x)/points.length
 const spread=sum(points,r=>(r.x-mean)**2)
 const variance=sum(points,r=>(r.energy-f.E_vac+f.chi*r.x)**2)/(points.length-2)
 const slopeSD=Math.sqrt(variance/spread),centerSD=Math.sqrt(variance/points.length)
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
function predictFilm(pairs,energy,nr){
 const opt=(nr**2-1)/(nr**2+1),values=[]
 for(const [chi,evac] of pairs){
  const w=((evac-energy)/chi+opt)/2
  if(w>=opt&&w<1)values.push((1+w)/(1-w))
 }
 values.sort((a,b)=>a-b)
 const quantile=q=>{
  if(!values.length)return null
  const i=q*(values.length-1),lo=Math.floor(i)
  return values[lo]+(i-lo)*(values[Math.ceil(i)]-values[lo])
 }
 return {epsilon:quantile(.5),p16:quantile(.16),p84:quantile(.84),
         rejected_pct:100*(pairs.length-values.length)/pairs.length,accepted:values.length}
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
function calibration(text){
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
  const e=eps>=0?Number(row[eps]):ref.epsilon,index=row[nr]?Number(row[nr]):ref.nr
  if(!Number.isFinite(e)||!Number.isFinite(index)||e<1||index<1)throw Error('Check constants for '+label)
  const n=index**2
  points.push({solvent:ref.Solvent,epsilon:e,nr:index,x:2*(e-1)/(e+1)-(n-1)/(n+1),energy:v>100?1240/v:v})
 }
 if(targets.length&&importedFrom!==text){films=targets;exampleFilms=false;importedFrom=text}
 return points
}
function filmPanel(p,f){
 const panel=$('films')
 const {pairs,slopeSD}=fitDraws(p,f)
 panel.innerHTML='<div class="flex"><h2>Film permittivity</h2><button id="filmDownload">Results CSV</button></div>'+
 '<p id="filmHint"></p><div id="filmRows"></div><div class="filmActions"><button id="addFilm">+ Add film</button><button id="importFilm">Import CSV</button><input id="filmFile" type="file" accept=".csv" hidden><button id="filmTemplate">Template</button><button id="clearFilms">Clear</button></div>'+
 '<div id="filmError" role="alert"></div><details><summary>How ε and uncertainty are calculated</summary><p>For E in eV, w = [(Eᵥₐ꜀ − E)/χ + (nᵣ² − 1)/(nᵣ² + 1)]/2 and ε = (1 + w)/(1 − w). Wavelengths use E = 1240/λ. Characterization uses n = 1.</p><p>10,000 reproducible joint Gaussian draws of χ and Eᵥₐ꜀ propagate fit covariance. Keep nᵣ² ≤ ε with w &lt; 1. The median and 16th–84th percentiles are conditional on accepted draws. High rejection can distort the interval. Film peak and nᵣ uncertainties and systematic model errors are not included.</p><p>Import a CSV with Film, nm, nr or Film, eV, nr. Import replaces these rows. Calculations stay in your browser.</p></details>'
 const hint=()=>{$('filmHint').textContent=exampleFilms?'Illustrative films for the Nile Red example. Replace the peaks and refractive indices with your measurements.':'Enter each film’s peak and refractive index. Estimates update with the calibration.'}
 const renderRows=()=>{
  hint()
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
    if(!(f.chi>1e-10)){result.textContent='Cannot infer ε from a flat or negative susceptibility.';return}
    const energy=film.unit==='nm'?1240/v:v
    const r=predictFilm(pairs,energy,nr)
    film.result=r
    const warnings=[]
    if(f.chi<=2*slopeSD)warnings.push('χ is poorly resolved.')
    if(r.rejected_pct>=20)warnings.push('High rejection. Treat this estimate with caution.')
    if(!r.accepted)warnings.splice(0,warnings.length,'No physical samples. Check the peak, nᵣ and calibration.')
    const x=(f.E_vac-energy)/f.chi
    if(x<Math.min(...p.map(v=>v.x))||x>Math.max(...p.map(v=>v.x)))warnings.push('Outside the calibration range.')
    result.innerHTML='<div class="filmStats"><strong>ε '+fmt(r.epsilon,2)+'</strong><span>68% interval '+(r.accepted?fmt(r.p16,2)+' – '+fmt(r.p84,2):'—')+'</span><span>'+fmt(r.rejected_pct,2)+'% rejected</span></div>'+(warnings.length?'<div class="caution">'+warnings.join(' ')+'</div>':'')
   }
   for(const input of card.querySelectorAll('[data-key]')){
    const key=input.dataset.key
    input.value=film[key]
    input.oninput=()=>{film[key]=input.value;exampleFilms=false;hint();if(key!=='name')update()}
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
    accepted:r.result?.accepted,chi_eV:f.chi,E_vac_eV:f.E_vac,calibration:p.map(z=>z.solvent).join(' | ')}))
  if(data.length)csv(data,'film_predictions')
 }
 renderRows()
}
