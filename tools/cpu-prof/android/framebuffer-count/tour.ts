// measuring only: walks through the scenes by itself, 10 s each; nothing is saved
let tourT=0,tourStep=-1;
function tour(dt:number):void {
  tourT+=dt;const step=Math.floor(tourT/10)%5;if(step===tourStep) return;tourStep=step;
  console.error("TOUR "+String(Math.floor(tourT))+" step "+String(step));
  intro.active=false;progress.welcomed=true;
  if(step===0 || step===4) {go(HUB);return;}
  ch=step-1;startLevel(0);
}
