// Tap or activate a label to open a bounded, keyboard-accessible explanation.
const criteria={
 'Emission prediction':'R² measures the fit to all selected points. Q² and MAE use predictions made by leaving each solvent out in turn. Strong requires Q² ≥ 0.80, moderate ≥ 0.50 and weak falls below 0.50. At least four solvents and a measurable response range are needed. A narrow energy range or a few large errors can lower Q². This score does not validate film ε.',
 'High rejection':'At least 20% of the 10,000 fit draws fall outside nᵣ² ≤ ε < ∞. This heuristic flags a filtered median that may shift or look too precise. Compare direct ε and check nᵣ.',
 'Extrapolation':'The film response (Eᵥₐ꜀ − E)/χ falls outside the calibration range of 2αₛₜ − αₒₚₜ. A wider range of calibration solvents would help.',
 'Direct inversion outside physical bounds':'The fitted coefficients imply ε below nᵣ² or no finite physical solution. The displayed median uses only accepted draws. Check the peak, refractive index and model.',
 'Weak χ':'The fitted susceptibility is at most twice its standard error. Small peak changes can produce large shifts in ε. Excluded from the weighted estimate.',
 'No physical samples':'No draw gives finite ε ≥ nᵣ². Check the calibration, film peak, units and refractive index.',
 'Nonpositive χ':'A flat or inverted slope cannot support the assumed positive response.',
 'Insufficient calibration':'At least three usable solution peaks at distinct responses are needed for a fit. Four are needed to check predictions on held-out solvents.',
 'Diagnostic only':'The source reports a peak, but its assignment or aggregation/preparation conditions do not support dielectric inversion. Retained as evidence; never pooled, even with an index override.',
 'Missing nᵣ':'The source does not supply a working film index here. Select a host and enter nᵣ to calculate a scenario.',
 'No validation':'At least four calibration solvents and a nonsingular fit in every holdout are required for weighting.',
 'Loading shift':'A higher dye loading coincides with a red shift in the same nominal host. Check aggregation, reabsorption, morphology and local polarity. Two points cannot identify a mechanism.',
 'Probe disagreement':'Two probe responses differ by more than twice their combined prediction error. Check spectral assignment, host preparation and specific interactions. This screening rule cannot establish a cause.',
 'Physical':'Protic solvents start unchecked because specific hydrogen bonding is absent from the model. The empirical verdict is reported separately.',
 'Exclude':'At least three DOI groups, at least two thirds showing improvement and median reduction in absolute α error strictly above 0.005. For protics the physical default applies independently.',
 'Review':'At least three groups. The median gain is positive or two thirds favor removal, but the full exclusion rule fails. Check sensitivity before removing this solvent.',
 'Limited data':'Fewer than three eligible DOI groups. A win in one paper alone cannot justify empirical exclusion.',
 'Retain':'At least three groups, nonpositive median gain and fewer than two thirds favoring removal. A separate physical default may still apply.',
 'α gain':'MAE with the candidate minus MAE without it, on the same held-out solvents. α = (ε − 1)/(ε + 1). Take medians within each DOI group and then across groups. Positive favors removal.',
 'Wins / groups':'A win means a positive median gain within one DOI group. Each source group gets one vote, regardless of how many probes it reports.',
 'Weighted estimate':'Pool direct α before physical filtering, once per probe. Higher held-out errors, weak slopes and extrapolation reduce precision. Between-probe scatter increases uncertainty. This exploratory estimate cannot distinguish local interactions from calibration bias.',
 'Preparation sensitivity':'The same probe was measured in multiple preparations. Their range is included in its uncertainty. Differences in processing, residual solvent or loading can shift the peak.'
}
criteria['Data-driven']=criteria.Exclude
function hint(key){
 return Object.hasOwn(criteria,key)?'<button type="button" class="tip" aria-haspopup="dialog" data-help="'+key+'">'+key+' ⓘ</button>':esc(key)
}
function tips(labels){return labels.map(hint).join(' ')}
function installTips(){
 const dialog=document.createElement('dialog')
 dialog.id='helpBox'
 dialog.setAttribute('aria-labelledby','helpName')
 dialog.setAttribute('aria-describedby','helpBody')
 dialog.innerHTML='<strong id="helpName"></strong><p id="helpBody"></p><form method="dialog"><button autofocus>Close</button></form>'
 document.body.appendChild(dialog)
 document.addEventListener('click',e=>{
  const button=e.target.closest('[data-help]')
  if(button){
   $('helpName').textContent=button.dataset.help
   $('helpBody').textContent=criteria[button.dataset.help]
   dialog.showModal()
  }else if(e.target===dialog)dialog.close()
 })
}

// Predictive error in alpha, evaluated before truncating any film draws.
function alphaError(points,f,x){
 if(points.length<4)return null
 const mean=sum(points,r=>r.x)/points.length
 const spread=sum(points,r=>(r.x-mean)**2)
 const variance=sum(points,r=>(r.energy-f.E_vac+f.chi*r.x)**2)/(points.length-2)
 const predictive=variance*(1+1/points.length+(x-mean)**2/spread)
 let cv=0
 for(const r of points){
  const g=fit(points.filter(z=>z!==r))
  if(!(g.chi>1e-10))return null
  cv+=((g.E_vac-r.energy)/g.chi-r.x)**2/4
 }
 const error=Math.sqrt(Math.max(cv/points.length,predictive/(4*f.chi**2)))
 return Number.isFinite(error)&&error>0?error:null
}
function randomEffects(probes){
 const sw=sum(probes,r=>1/r.v),mean=sum(probes,r=>r.a/r.v)/sw
 const q=sum(probes,r=>(r.a-mean)**2/r.v)
 const c=sw-sum(probes,r=>1/r.v**2)/sw
 const tau2=c>0?Math.max(0,(q-probes.length+1)/c):0
 const weight=r=>1/(r.v+tau2),total=sum(probes,weight)
 return {a:sum(probes,r=>r.a*weight(r))/total,se:1/Math.sqrt(total),
         weights:probes.map(r=>weight(r)/total),tau2}
}
function consensus(rows){
 const groups=new Map(),probes=[]
 for(const r of rows){
  r.weight_pct=0
  r.pooled_epsilon=null
  r.pool_check=''
  if(!r.alpha_error||!r.accepted||r.weak)continue
  if(!groups.has(r.probe))groups.set(r.probe,[])
  groups.get(r.probe).push(r)
 }
 for(const [name,items] of groups){
  const values=items.map(r=>r.alpha).sort((a,b)=>a-b),mid=Math.floor(values.length/2)
  const a=(values[mid]+values[values.length-1-mid])/2
  // Repeated films share the fit. Do not divide calibration variance by count.
  const v=Math.max(...items.map(r=>r.alpha_error))**2+sum(items,r=>(r.alpha-a)**2)/items.length
  probes.push({name,items,a,v})
 }
 if(probes.length<2)return {probes}
 const est=randomEffects(probes)
 const floor=Math.max(...probes.flatMap(p=>p.items.map(r=>r.nr**2)))
 const inverse=a=>a<1?(1+a)/(1-a):null
 const value=inverse(est.a),valid=value!==null&&value>=floor
 const conflict=probes.some(p=>probes.some(t=>Math.abs(p.a-t.a)>2*Math.sqrt(p.v+t.v)))
 probes.forEach((p,i)=>{
  p.percent=100*est.weights[i]
  for(const r of p.items){
   r.weight_pct=p.percent/p.items.length
   r.pooled_epsilon=valid?value:null
   r.pool_check=conflict?'Probe disagreement':''
  }
 })
 return {probes,conflict,value:valid?value:null,low:inverse(est.a-est.se),high:inverse(est.a+est.se),floor}
}
function summaryCard(results){
 const {probes,conflict,value,low,high,floor}=consensus(results)
 if(probes.length<2)return '<div class="why">No combined ε. Fewer than two distinct probes have a resolved slope, physical draws and a usable held-out error.</div>'
 const sensitivity=probes.length<3?'':'<details><summary>Leave one probe out</summary>'+probes.map(p=>{
  const others=probes.filter(t=>t!==p),a=randomEffects(others).a
  const estimate=a<1?(1+a)/(1-a):null
  const bound=Math.max(...others.flatMap(t=>t.items.map(r=>r.nr**2)))
  return '<p>Without '+esc(p.name)+' · '+(estimate>=bound?'ε '+fmt(estimate,2):'Outside physical bounds')+'</p>'
 }).join('')+'</details>'
 const range=low>=floor&&high!=null?'Approximate ±1 SE range '+fmt(low,2)+' – '+fmt(high,2):'Uncertainty crosses a physical boundary.'
 return '<div class="why data">'+hint('Weighted estimate')+' <strong>'+(value==null?'Outside physical bounds':'ε '+fmt(value,2))+'</strong><p>'+range+' '+(conflict?hint('Probe disagreement'):'')+'</p>'+
 probes.map(p=>'<div class="weight"><span>'+esc(p.name)+'</span><meter min="0" max="100" value="'+p.percent+'"></meter><span>'+fmt(p.percent,1)+'%</span></div>').join('')+
 sensitivity+'<p>Exploratory host estimate. One contribution per probe. A shared host name does not guarantee matching preparation or loading.</p></div>'
}
