"""Test prompts, fixed before any training clip exists. seen = place and action both planned for
training (never as this pair); new = place and action that training must never contain."""
import json
WHO={'bibi':"Bibi, an anime girl with brown hair in two side buns and teal eyes, wearing a green dress with a white apron, a cream blouse and brown lace-up boots",
'rubi':"Rubi, an anime girl with long blonde hair fading to pink in a side ponytail with a green ribbon and blue eyes, wearing a white blouse with puffy sleeves, a pink frilled skirt and white stockings"}
STYLE="3D anime style, cel shaded, bright colours."
T=[('bibi','seen',"waves hello in a sunny park"),('bibi','seen',"jumps with joy on a beach"),
('bibi','new',"walks through a green rice field at sunrise"),('bibi','new',"holds a red umbrella in the rain on a city street"),
('rubi','seen',"dances in a cosy bedroom"),('rubi','seen',"walks through a sunny park"),
('rubi','new',"stands in falling snow in front of a small wooden cabin"),('rubi','new',"eats an ice cream cone at a night market with glowing lanterns")]
NEG="Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards"
def line(who,does): return f"{WHO[who]}, {does}. {STYLE}"
if __name__=='__main__':
    d={f'{i+1}-{w}-{k}':line(w,a) for i,(w,k,a) in enumerate(T)}; d['neg']=NEG
    json.dump(d,open('test_prompts.json','w'),indent=1); print(len(d)-1,'prompts')
