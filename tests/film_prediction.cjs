// Run the actual standalone dashboard without a network or browser dependency.
const assert=require('node:assert/strict')
const html=require('node:fs').readFileSync(__dirname+'/../docs/index.html','utf8')
const js=html.split('<script>')[1].split('</script>')[0]
new Function(js) // syntax of the complete script
const body=js.split("window.addEventListener('hashchange'")[0].replace(/^installTips\(\)/m,'')
const elements=new Map()
const doc={getElementById(id){
 if(!elements.has(id))elements.set(id,{value:'',selectedIndex:0,validity:{},replaceChildren(){}})
 return elements.get(id)
}}
new Function('document','location','Option','assert',body+`
 run=runs[0]
 filmAtlas()
 assert.match($('fxOptical').innerHTML,/6 matched hosts/)
 assert.match($('fxResults').innerHTML,/Thesis PDF/)
 assert.doesNotMatch($('fxResults').innerHTML,/High rejection|≥20% rejected/)
 $('fxHost').value='TCTA'
 $('fxHost').onchange()
 assert.match($('fxResults').innerHTML,/Single probe/)
 const groups=raw.filter(t=>t.host).map(t=>({...t,points:run.p.filter(r=>r.series===t.series)}))
 const scores=benchmarkRows(groups,run.omit)
 assert.deepEqual(scores.map(r=>r.count),[2,3,7,4,1,1])
 for(const r of scores){
  assert.ok(r.low<=r.values[1]&&r.values[1]<=r.high)
  assert.ok(r.values.slice(0,5).every(Number.isFinite))
 }
 const mae=i=>sum(scores,r=>Math.abs(r.target-r.values[i]))/scores.length
 assert.deepEqual([0,1,2,3,4].map(i=>mae(i).toFixed(3)),['0.622','0.621','0.576','0.639','0.590'])
 const ps=scores.find(r=>r.name==='PS')
 assert.ok(ps.values[0]<ps.values[1])
 const synthetic=[{probe:'a',nr:1.5,accepted:1,weak:true,alpha:.5,alpha_error:.2},
                  {probe:'b',nr:1.5,accepted:9000,weak:false,alpha:.5,alpha_error:.1}]
 consensus(synthetic)
 assert.ok(Math.abs(synthetic[0].weight_pct-20)<1e-8)
 assert.equal(predictFilm([[-1,2]],2,1.5).epsilon,null)
 filmNoise.meV=filmNoise.n=0
 const point=predictFilm([[.5,2.4]],2,1.5)
 assert.equal(point.p84,point.p16)
 assert.ok(point.epsilon>=2.25)
 console.log('Film dashboard checks passed')
`)(doc,{hash:''},class Option{},assert)
