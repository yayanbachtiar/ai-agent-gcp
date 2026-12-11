
document.addEventListener('DOMContentLoaded',function(){
  var btn=document.getElementById('menuBtn');
  var sb=document.getElementById('sidebar');
  if(btn&&sb){btn.addEventListener('click',function(){sb.classList.toggle('open');});}
  var input=document.getElementById('searchInput');
  var box=document.getElementById('searchResults');
  if(!input||!box||typeof SEARCH_INDEX==='undefined')return;
  function render(q){
    q=q.trim().toLowerCase();
    if(q.length<2){box.style.display='none';box.innerHTML='';return;}
    var hits=SEARCH_INDEX.filter(function(p){
      return (p.t+' '+p.k+' '+p.d).toLowerCase().indexOf(q)!==-1;
    }).slice(0,8);
    if(!hits.length){box.innerHTML='<div class="none">No pages match "'+q+'". Try "approval", "Slack", or "billing".</div>';}
    else{box.innerHTML=hits.map(function(p){
      return '<a href="'+p.u+'">'+p.t+'<small>'+p.d+'</small></a>';
    }).join('');}
    box.style.display='block';
  }
  input.addEventListener('input',function(){render(input.value);});
  input.addEventListener('focus',function(){render(input.value);});
  document.addEventListener('click',function(e){
    if(!box.contains(e.target)&&e.target!==input){box.style.display='none';}
  });
});
