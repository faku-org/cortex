// Two extra paraphrases per biology fact. Same meaning, answer and suffix as the originals.

const NUM = ' Respondé solo con el número.'
const WORD = ' Respondé con una sola palabra.'

export const BIOLOGY_EXTRA_QUESTIONS: Record<string, [string, string]> = {
  'camaras-corazon': [
    '¿Cuántas cámaras componen el corazón humano?' + NUM,
    'Indicá el número de cámaras que tiene el corazón de una persona.' + NUM,
  ],
  'ventriculos-corazon': [
    '¿Cuántos ventrículos componen el corazón humano?' + NUM,
    '¿Cuántos ventrículos hay en el corazón de una persona?' + NUM,
  ],
  'auriculas-corazon': [
    '¿Cuántas aurículas componen el corazón humano?' + NUM,
    '¿Cuántas aurículas hay en el corazón de una persona?' + NUM,
  ],
  'valvulas-corazon': [
    '¿Cuántas válvulas componen el corazón humano?' + NUM,
    '¿Cuántas válvulas hay en el corazón de una persona?' + NUM,
  ],
  'huesos-adulto': [
    '¿Cuántos huesos componen el esqueleto de una persona adulta?' + NUM,
    '¿Cuántos huesos hay en el cuerpo de un adulto?' + NUM,
  ],
  'dientes-leche': [
    '¿Cuántos dientes temporales tiene la dentición de un niño?' + NUM,
    '¿Cuántos dientes de leche hay en la boca de un niño?' + NUM,
  ],
  'dientes-permanentes': [
    '¿Cuántos dientes definitivos tiene una persona adulta?' + NUM,
    '¿Cuántos dientes hay en la dentición permanente de un adulto?' + NUM,
  ],
  costillas: [
    '¿Cuántas costillas componen el tórax de una persona?' + NUM,
    '¿Cuántas costillas hay en el cuerpo humano?' + NUM,
  ],
  'huesos-mano': [
    '¿Cuántos huesos componen la mano de una persona?' + NUM,
    '¿Cuántos huesos hay en una mano humana?' + NUM,
  ],
  'cromosomas-humanos': [
    '¿Cuántos cromosomas contiene una célula del cuerpo humano?' + NUM,
    '¿Cuál es la cantidad de cromosomas de una célula somática humana?' + NUM,
  ],
  'pares-cromosomas': [
    '¿Cuántos pares cromosómicos tiene una célula diploide humana?' + NUM,
    '¿Cuál es la cantidad de pares de cromosomas del ser humano?' + NUM,
  ],
  pulmones: [
    '¿Cuántos pulmones hay en el cuerpo humano?' + NUM,
    '¿Cuántos pulmones componen el aparato respiratorio de una persona?' + NUM,
  ],
  rinones: [
    '¿Cuántos riñones hay en el cuerpo de una persona?' + NUM,
    '¿Cuántos riñones componen el aparato urinario humano?' + NUM,
  ],
  cervicales: [
    '¿Cuántas vértebras cervicales componen la columna de una persona?' + NUM,
    '¿Cuántas vértebras cervicales hay en el cuello humano?' + NUM,
  ],
  toracicas: [
    '¿Cuántas vértebras torácicas componen la columna de una persona?' + NUM,
    '¿Cuántas vértebras torácicas hay en el tórax humano?' + NUM,
  ],
  'patas-insecto': [
    '¿Cuántas patas presenta un insecto?' + NUM,
    '¿Cuántas patas hay en el cuerpo de un insecto?' + NUM,
  ],
  'patas-arana': [
    '¿Cuántas patas presenta una araña?' + NUM,
    '¿Cuántas patas hay en el cuerpo de una araña?' + NUM,
  ],
  'alas-mariposa': [
    '¿Cuántas alas presenta una mariposa?' + NUM,
    '¿Cuántas alas hay en el cuerpo de una mariposa?' + NUM,
  ],
  'patas-cangrejo': [
    '¿Cuántas patas presenta un cangrejo?' + NUM,
    '¿Cuántas patas hay en el cuerpo de un cangrejo?' + NUM,
  ],
  'tentaculos-pulpo': [
    '¿Cuántos tentáculos presenta un pulpo?' + NUM,
    '¿Cuántos tentáculos hay en el cuerpo de un pulpo?' + NUM,
  ],
  'corazones-pulpo': [
    '¿Cuántos corazones presenta un pulpo?' + NUM,
    '¿Cuántos corazones hay en el cuerpo de un pulpo?' + NUM,
  ],
  'patas-escorpion': [
    '¿Cuántas patas presenta un escorpión?' + NUM,
    '¿Cuántas patas hay en el cuerpo de un escorpión?' + NUM,
  ],
  'cromosomas-mosca': [
    '¿Cuántos cromosomas tiene Drosophila melanogaster?' + NUM,
    '¿Cuántos cromosomas hay en las células de la mosca del vinagre?' + NUM,
  ],
  'cromosomas-chimpance': [
    '¿Cuántos cromosomas hay en una célula del chimpancé?' + NUM,
    '¿Cuál es la cantidad de cromosomas de Pan troglodytes?' + NUM,
  ],
  'cromosomas-perro': [
    '¿Cuántos cromosomas hay en una célula de un perro?' + NUM,
    '¿Cuál es la cantidad de cromosomas de Canis familiaris?' + NUM,
  ],
  mitocondria: [
    '¿Cuál es el orgánulo encargado de la respiración celular aeróbica?' + WORD,
    '¿En qué estructura celular se produce la mayor parte del ATP?' + WORD,
  ],
  cloroplasto: [
    '¿Cuál es el orgánulo encargado de la fotosíntesis en las plantas?' + WORD,
    '¿En qué orgánulo vegetal se capta la luz del sol?' + WORD,
  ],
  ribosoma: [
    '¿Cuál es el orgánulo responsable de la síntesis de proteínas?' + WORD,
    '¿En qué estructura celular se ensamblan los aminoácidos en cadenas?' +
      WORD,
  ],
  nucleo: [
    '¿Cuál es el orgánulo que guarda el ADN de una célula eucariota?' + WORD,
    '¿Qué estructura celular contiene los cromosomas en una célula eucariota?' +
      WORD,
  ],
  lisosoma: [
    '¿Cuál es el orgánulo que digiere desechos dentro de la célula?' + WORD,
    '¿En qué estructura celular se degradan materiales con enzimas hidrolíticas?' +
      WORD,
  ],
  vacuola: [
    '¿Cuál es el orgánulo que guarda agua en la célula vegetal?' + WORD,
    '¿Qué estructura de la célula vegetal mantiene la presión de turgencia?' +
      WORD,
  ],
  golgi: [
    '¿Cuál es el orgánulo que empaqueta proteínas para su secreción?' + WORD,
    '¿En qué orgánulo se completa el procesamiento de proteínas?' + WORD,
  ],
  peroxisoma: [
    '¿Cuál es el orgánulo que descompone el peróxido de hidrógeno?' + WORD,
    '¿En qué orgánulo celular actúa la catalasa?' + WORD,
  ],
  membrana: [
    '¿Cuál es la estructura que separa la célula del medio externo?' + WORD,
    '¿Qué estructura celular está formada por una bicapa de fosfolípidos?' +
      WORD,
  ],
  'pared-celular': [
    '¿Cuál es la estructura que rodea y protege a la célula vegetal?' + WORD,
    '¿Qué cubierta rígida de la célula vegetal está hecha de celulosa?' + WORD,
  ],
  'adenina-timina': [
    '¿Con cuál base nitrogenada se aparea la adenina en el ADN?' + WORD,
    '¿Qué base del ADN forma par con la adenina?' + WORD,
  ],
  'timina-adenina': [
    '¿Con cuál base nitrogenada se aparea la timina en el ADN?' + WORD,
    '¿Qué base del ADN forma par con la timina?' + WORD,
  ],
  'citosina-guanina': [
    '¿Con cuál base nitrogenada se aparea la citosina en el ADN?' + WORD,
    '¿Qué base del ADN forma par con la citosina?' + WORD,
  ],
  'guanina-citosina': [
    '¿Con cuál base nitrogenada se aparea la guanina en el ADN?' + WORD,
    '¿Qué base del ADN forma par con la guanina?' + WORD,
  ],
  uracilo: [
    '¿Cuál es la base nitrogenada que sustituye a la timina en el ARN?' + WORD,
    '¿Qué base del ARN se aparea con la adenina?' + WORD,
  ],
  desoxirribosa: [
    '¿Cómo se llama el azúcar presente en el ADN?' + WORD,
    '¿Cuál es el glúcido que forma los nucleótidos del ADN?' + WORD,
  ],
  transcripcion: [
    '¿Qué proceso permite obtener ARN a partir de un molde de ADN?' + WORD,
    '¿Cómo se denomina el proceso de copiar un gen de ADN a ARN?' + WORD,
  ],
  traduccion: [
    '¿Qué proceso convierte la información del ARNm en una proteína?' + WORD,
    '¿Cómo se denomina la etapa en la que el ribosoma arma una cadena de aminoácidos?' +
      WORD,
  ],
  aminoacido: [
    '¿Cuál es la unidad estructural que constituye las proteínas?' + WORD,
    '¿Qué molécula tiene grupo amino y grupo carboxilo y forma las proteínas?' +
      WORD,
  ],
  codon: [
    '¿Cómo se denomina cada grupo de tres bases del ARNm que indica un aminoácido?' +
      WORD,
    '¿Qué nombre recibe la secuencia de tres nucleótidos que codifica un aminoácido?' +
      WORD,
  ],
  gen: [
    '¿Cuál es el segmento de ADN que lleva la información de un carácter hereditario?' +
      WORD,
    '¿Cómo se denomina la unidad del material genético que codifica un producto funcional?' +
      WORD,
  ],
  mitosis: [
    '¿Cómo se llama la división que da lugar a dos células hijas idénticas?' +
      WORD,
    '¿Qué proceso de división celular conserva el número de cromosomas?' + WORD,
  ],
  meiosis: [
    '¿Cómo se llama la división celular que origina gametos?' + WORD,
    '¿Qué proceso de división reduce a la mitad los cromosomas?' + WORD,
  ],
  osmosis: [
    '¿Cómo se denomina el paso de agua a través de una membrana semipermeable?' +
      WORD,
    '¿Qué proceso permite que el agua cruce una membrana selectivamente permeable?' +
      WORD,
  ],
  apoptosis: [
    '¿Cómo se denomina el mecanismo de muerte celular programada?' + WORD,
    '¿Qué proceso controlado lleva a una célula a autodestruirse sin dañar el tejido?' +
      WORD,
  ],
  glucosa: [
    '¿Cuál es el monosacárido principal que usan las células para obtener energía?' +
      WORD,
    '¿Qué azúcar de seis carbonos se obtiene en la fotosíntesis?' + WORD,
  ],
  almidon: [
    '¿Cuál es el polisacárido de reserva que acumulan las plantas?' + WORD,
    '¿Qué sustancia de reserva de las plantas está formada por glucosa?' + WORD,
  ],
  glucogeno: [
    '¿Cuál es el polisacárido que guardan los animales en el hígado?' + WORD,
    '¿Cómo se llama el carbohidrato de reserva de los animales?' + WORD,
  ],
  fosfolipidos: [
    '¿Cuáles son los lípidos que constituyen la membrana plasmática?' + WORD,
    '¿Qué tipo de moléculas forman la doble capa de la membrana celular?' +
      WORD,
  ],
  atp: [
    '¿Qué molécula utiliza la célula para almacenar y transferir energía?' +
      WORD,
    '¿Cuál es la sigla del trifosfato de adenosina?' + WORD,
  ],
  clorofila: [
    '¿Cuál es el pigmento que absorbe la luz solar en los cloroplastos?' + WORD,
    '¿Qué sustancia le da el color verde a las plantas?' + WORD,
  ],
  xilema: [
    '¿Cuál es el tejido que conduce el agua desde la raíz hasta las hojas?' +
      WORD,
    '¿Qué tejido vascular de la planta transporta la savia bruta?' + WORD,
  ],
  floema: [
    '¿Cuál es el tejido que transporta la savia elaborada por la planta?' +
      WORD,
    '¿Qué tejido vascular distribuye los azúcares producidos en la fotosíntesis?' +
      WORD,
  ],
  estoma: [
    '¿Cuál es el poro de la hoja que controla la pérdida de agua y el paso de gases?' +
      WORD,
    '¿Qué estructura de la epidermis foliar está flanqueada por células oclusivas?' +
      WORD,
  ],
  raiz: [
    '¿Qué órgano vegetal crece bajo tierra y absorbe agua y sales minerales?' +
      WORD,
    '¿Cuál es el órgano subterráneo que tiene pelos absorbentes?' + WORD,
  ],
  hoja: [
    '¿Cuál es el órgano de la planta donde ocurre la mayor parte de la fotosíntesis?' +
      WORD,
    '¿Qué órgano vegetal laminar contiene cloroplastos y realiza el intercambio gaseoso?' +
      WORD,
  ],
  cuticula: [
    '¿Cuál es la capa que recubre la hoja y evita que pierda agua?' + WORD,
    '¿Qué cubierta cerosa impermeabiliza la superficie de las hojas?' + WORD,
  ],
  'corazon-organo': [
    '¿Cuál es el órgano que impulsa la sangre por todo el organismo?' + WORD,
    '¿Qué órgano musculoso mantiene en movimiento la circulación?' + WORD,
  ],
  'pulmones-organo': [
    '¿Cuáles son los órganos encargados del intercambio de gases en la respiración?' +
      WORD,
    '¿Qué órganos del tórax absorben oxígeno y liberan dióxido de carbono?' +
      WORD,
  ],
  'rinon-organo': [
    '¿Cuál es el órgano que depura la sangre y forma la orina?' + WORD,
    '¿Qué órgano mantiene el equilibrio hídrico y elimina desechos nitrogenados?' +
      WORD,
  ],
  higado: [
    '¿Cuál es el órgano encargado de elaborar la bilis?' + WORD,
    '¿Qué glándula del abdomen metaboliza nutrientes y toxinas y guarda glucógeno?' +
      WORD,
  ],
  pancreas: [
    '¿Cuál es la glándula que secreta insulina y glucagón?' + WORD,
    '¿Qué órgano segrega enzimas digestivas y hormonas que regulan la glucosa?' +
      WORD,
  ],
  estomago: [
    '¿Cuál es el órgano donde los alimentos se mezclan con jugo gástrico?' +
      WORD,
    '¿Qué órgano muscular recibe el alimento desde el esófago y lo digiere con ácido?' +
      WORD,
  ],
  tendon: [
    '¿Cuál es el tejido que fija el músculo al hueso?' + WORD,
    '¿Qué estructura fibrosa une el extremo de un músculo con el hueso?' + WORD,
  ],
  ligamento: [
    '¿Cuál es el tejido que mantiene unidos dos huesos en una articulación?' +
      WORD,
    '¿Qué estructura fibrosa da estabilidad a la articulación entre dos huesos?' +
      WORD,
  ],
  hemoglobina: [
    '¿Cuál es la proteína de los glóbulos rojos que transporta oxígeno?' + WORD,
    '¿Qué proteína presente en los eritrocitos se une al oxígeno?' + WORD,
  ],
  eritrocitos: [
    '¿Cómo se denomina a las células rojas de la sangre?' + WORD,
    '¿Cuál es el nombre de las células sanguíneas que llevan oxígeno?' + WORD,
  ],
  leucocitos: [
    '¿Cómo se denomina a las células blancas de la sangre?' + WORD,
    '¿Cuál es el nombre de las células sanguíneas encargadas de la defensa del organismo?' +
      WORD,
  ],
  plaquetas: [
    '¿Cómo se llaman los fragmentos celulares que permiten la coagulación?' +
      WORD,
    '¿Cuáles son los elementos de la sangre que ayudan a cerrar las heridas?' +
      WORD,
  ],
  neurona: [
    '¿Cuál es la célula encargada de conducir las señales eléctricas del sistema nervioso?' +
      WORD,
    '¿Qué célula nerviosa presenta dendritas, cuerpo celular y axón?' + WORD,
  ],
  cerebelo: [
    '¿Cuál es la estructura del encéfalo que controla la postura y el equilibrio?' +
      WORD,
    '¿Qué parte del cerebro coordina los movimientos precisos?' + WORD,
  ],
  ovulo: [
    '¿Cómo se llama la célula sexual femenina que produce el ovario?' + WORD,
    '¿Cuál es la célula reproductora femenina que interviene en la fecundación?' +
      WORD,
  ],
  espermatozoide: [
    '¿Cómo se llama la célula sexual masculina que produce el testículo?' +
      WORD,
    '¿Cuál es la célula reproductora masculina con flagelo que fecunda al óvulo?' +
      WORD,
  ],
  fecundacion: [
    '¿Cómo se denomina la fusión entre un óvulo y un espermatozoide?' + WORD,
    '¿Qué proceso da origen a un cigoto a partir de los gametos?' + WORD,
  ],
  cigoto: [
    '¿Cómo se denomina la célula que resulta de la unión de los gametos?' +
      WORD,
    '¿Cuál es la primera célula que se forma tras la fecundación?' + WORD,
  ],
  aves: [
    '¿Qué grupo de vertebrados se caracteriza por tener plumas y pico?' + WORD,
    '¿A qué clase pertenecen animales como el águila y el pingüino?' + WORD,
  ],
  peces: [
    '¿Qué grupo de vertebrados acuáticos respira mediante branquias?' + WORD,
    '¿A qué clase pertenecen el salmón y el tiburón?' + WORD,
  ],
  mamiferos: [
    '¿Qué clase de vertebrados amamanta a sus crías?' + WORD,
    '¿A qué grupo pertenecen el ser humano y el perro?' + WORD,
  ],
  hongos: [
    '¿Qué reino agrupa a las levaduras, los mohos y las setas?' + WORD,
    '¿A qué reino de organismos con pared de quitina pertenece el hongo del pan?' +
      WORD,
  ],
  procariota: [
    '¿Cómo se denomina la célula que no tiene núcleo ni organelos con membrana?' +
      WORD,
    '¿Qué tipo de organización celular presentan las bacterias y las arqueas?' +
      WORD,
  ],
  eucariota: [
    '¿Cómo se denomina la célula que tiene núcleo rodeado por una membrana?' +
      WORD,
    '¿Qué tipo de organización celular presentan los hongos, las plantas y los animales?' +
      WORD,
  ],
}
