(function(){
  const audio = document.getElementById('player');
  const src = 'hls/stream.m3u8';
  if (window.Hls && Hls.isSupported()) {
    const hls = new Hls();
    hls.loadSource(src);
    hls.attachMedia(audio);
    hls.on(Hls.Events.MANIFEST_PARSED, ()=> audio.play().catch(()=>{}));
  } else if (audio.canPlayType('application/vnd.apple.mpegurl')) {
    audio.src = src;
    audio.play().catch(()=>{});
  }
})();
