// NEMO loads a scalar object array via np.load(..., allow_pickle=True).item().
// Write only this fixed spec2epsilon schema. Variable text is length-prefixed UTF-8.
function nemoFile(molecule,f,cov){
 const enc=new TextEncoder(),chunks=[]
 const raw=(...bytes)=>chunks.push(Uint8Array.from(bytes))
 const ascii=s=>chunks.push(enc.encode(s))
 function string(s){
  const bytes=enc.encode(s),n=bytes.length
  raw(0x58,n,n>>>8,n>>>16,n>>>24) // BINUNICODE
  chunks.push(bytes)
 }
 function number(x){
  const data=new Uint8Array(9)
  data[0]=0x47 // BINFLOAT, big endian
  new DataView(data.buffer).setFloat64(1,x)
  chunks.push(data)
 }
 // NPY 1.0 header, padded to a 128-byte boundary.
 raw(0x93);ascii('NUMPY');raw(1,0,118,0)
 ascii("{'descr': '|O', 'fortran_order': False, 'shape': (), }".padEnd(117)+'\n')
 // Protocol 3 ndarray reconstruction, using the NumPy 1.x/2.x common path.
 raw(0x80,3)
 ascii('cnumpy.core.multiarray\n_reconstruct\ncnumpy\nndarray\n')
 raw(0x4b,0,0x85,0x43,1,98,0x87,0x52) // ndarray, (0,), b'b'
 raw(0x28,0x4b,1,0x29) // state, version 1, shape ()
 ascii('cnumpy\ndtype\n');string('O');raw(0x85,0x52)
 raw(0x89,0x5d,0x7d,0x28) // C order, list containing one dictionary
 string('schema_version');raw(0x4b,1)
 string('generated_utc');string(new Date().toISOString())
 string('molecule');string(molecule)
 string('E_vac');number(f.E_vac)
 string('chi');number(f.chi)
 string('covariance_matrix')
 raw(0x5d,0x28)
 for(const row of cov){
  raw(0x5d,0x28);number(row[0]);number(row[1]);raw(0x65)
 }
 ascii('euatb.') // APPENDS, SETITEMS, APPEND, TUPLE, BUILD, STOP
 return new Blob(chunks,{type:'application/octet-stream'})
}

function canExport(f,stats){
 const [[a,b],[,d]]=stats.cov
 return [a,b,d,f.chi,f.E_vac].every(Number.isFinite)&&a>0&&d-b*b/a>Number.EPSILON*d*8&&
  Math.sqrt(stats.variance)>Number.EPSILON*Math.max(1,Math.abs(f.E_vac))*16
}
function bindNemo(molecule,f,p){
 const stats=fitStats(p,f),button=$('saveNemo')
 if(!canExport(f,stats)){
  button.disabled=true
  $('nemoNote').textContent='NEMO requires a positive definite covariance. Check the solvent range and whether the residual variance is zero.'
  return
 }
 const stem=molecule.replace(/[^A-Za-z0-9._-]+/g,'_').replace(/^[._-]+|[._]+$/g,'')||'molecule'
 button.onclick=()=>{
  const link=document.createElement('a')
  link.download=stem+'.npy'
  link.href=URL.createObjectURL(nemoFile(molecule,f,stats.cov))
  document.body.appendChild(link);link.click();link.remove()
  setTimeout(()=>URL.revokeObjectURL(link.href),30000)
 }
 $('nemoNote').textContent='nemo -c output.log '+stem+'.npy'
}
