// Curated Spanish biology facts with four paraphrases each and short exact answers.

export interface BiologyFact {
  id: string
  category: string
  answer: string
  /** Four unique paraphrases. The generator assigns two to train, one to val, one to test. */
  questions: [string, string, string, string]
}

const NUM = ' Respondé solo con el número.'
const WORD = ' Respondé con una sola palabra.'

const f = (
  id: string,
  category: string,
  answer: string,
  q: [string, string, string, string],
): BiologyFact => ({ id, category, answer, questions: q })

export const BIOLOGY_FACTS: readonly BiologyFact[] = [
  // Human anatomy and counts.
  f('camaras-corazon', 'anatomia', '4', [
    '¿Cuántas cámaras tiene el corazón humano?' + NUM,
    '¿Cuál es el número de cámaras del corazón humano?' + NUM,
    '¿Cuántas cavidades principales tiene el corazón humano?' + NUM,
    'El corazón humano, ¿cuántas cámaras tiene?' + NUM,
  ]),
  f('ventriculos-corazon', 'anatomia', '2', [
    '¿Cuántos ventrículos tiene el corazón humano?' + NUM,
    '¿Cuál es el número de ventrículos del corazón humano?' + NUM,
    '¿Cuántos ventrículos posee el corazón de una persona?' + NUM,
    'El corazón humano, ¿cuántos ventrículos tiene?' + NUM,
  ]),
  f('auriculas-corazon', 'anatomia', '2', [
    '¿Cuántas aurículas tiene el corazón humano?' + NUM,
    '¿Cuál es el número de aurículas del corazón humano?' + NUM,
    '¿Cuántas aurículas posee el corazón de una persona?' + NUM,
    'El corazón humano, ¿cuántas aurículas tiene?' + NUM,
  ]),
  f('valvulas-corazon', 'anatomia', '4', [
    '¿Cuántas válvulas tiene el corazón humano?' + NUM,
    '¿Cuál es el número de válvulas del corazón humano?' + NUM,
    '¿Cuántas válvulas posee el corazón de una persona?' + NUM,
    'El corazón humano, ¿cuántas válvulas tiene?' + NUM,
  ]),
  f('huesos-adulto', 'anatomia', '206', [
    '¿Cuántos huesos tiene el cuerpo humano adulto?' + NUM,
    '¿Cuál es el número de huesos de un adulto humano?' + NUM,
    '¿Cuántos huesos forman el esqueleto humano adulto?' + NUM,
    'Un adulto humano, ¿cuántos huesos tiene?' + NUM,
  ]),
  f('dientes-leche', 'anatomia', '20', [
    '¿Cuántos dientes de leche tiene un niño?' + NUM,
    '¿Cuál es el número de dientes temporales de un niño?' + NUM,
    '¿Cuántos dientes de leche forman la dentición infantil?' + NUM,
    'Un niño, ¿cuántos dientes de leche tiene?' + NUM,
  ]),
  f('dientes-permanentes', 'anatomia', '32', [
    '¿Cuántos dientes permanentes tiene un adulto?' + NUM,
    '¿Cuál es el número de dientes definitivos de un adulto?' + NUM,
    '¿Cuántos dientes forman la dentición permanente humana?' + NUM,
    'Un adulto, ¿cuántos dientes permanentes tiene?' + NUM,
  ]),
  f('costillas', 'anatomia', '24', [
    '¿Cuántas costillas tiene el cuerpo humano?' + NUM,
    '¿Cuál es el número de costillas de una persona?' + NUM,
    '¿Cuántas costillas forman la caja torácica humana?' + NUM,
    'El ser humano, ¿cuántas costillas tiene?' + NUM,
  ]),
  f('huesos-mano', 'anatomia', '27', [
    '¿Cuántos huesos tiene una mano humana?' + NUM,
    '¿Cuál es el número de huesos de la mano de una persona?' + NUM,
    '¿Cuántos huesos forman cada mano humana?' + NUM,
    'Una mano humana, ¿cuántos huesos tiene?' + NUM,
  ]),
  f('cromosomas-humanos', 'anatomia', '46', [
    '¿Cuántos cromosomas tiene una célula somática humana?' + NUM,
    '¿Cuál es el número total de cromosomas de una célula humana?' + NUM,
    '¿Cuántos cromosomas hay en una célula diploide humana?' + NUM,
    'Una célula somática humana, ¿cuántos cromosomas tiene?' + NUM,
  ]),
  f('pares-cromosomas', 'anatomia', '23', [
    '¿Cuántos pares de cromosomas tiene el ser humano?' + NUM,
    '¿Cuál es el número de pares cromosómicos de una persona?' + NUM,
    '¿Cuántos pares de cromosomas hay en una célula diploide humana?' + NUM,
    'El ser humano, ¿cuántos pares de cromosomas tiene?' + NUM,
  ]),
  f('pulmones', 'anatomia', '2', [
    '¿Cuántos pulmones tiene el ser humano?' + NUM,
    '¿Cuál es el número de pulmones de una persona?' + NUM,
    '¿Cuántos pulmones forman el sistema respiratorio humano?' + NUM,
    'El ser humano, ¿cuántos pulmones tiene?' + NUM,
  ]),
  f('rinones', 'anatomia', '2', [
    '¿Cuántos riñones tiene una persona?' + NUM,
    '¿Cuál es el número de riñones del cuerpo humano?' + NUM,
    '¿Cuántos riñones forman el sistema urinario humano?' + NUM,
    'El ser humano, ¿cuántos riñones tiene?' + NUM,
  ]),
  f('cervicales', 'anatomia', '7', [
    '¿Cuántas vértebras cervicales tiene el ser humano?' + NUM,
    '¿Cuál es el número de vértebras cervicales humanas?' + NUM,
    '¿Cuántas vértebras hay en la región cervical humana?' + NUM,
    'La columna humana, ¿cuántas vértebras cervicales tiene?' + NUM,
  ]),
  f('toracicas', 'anatomia', '12', [
    '¿Cuántas vértebras torácicas tiene el ser humano?' + NUM,
    '¿Cuál es el número de vértebras torácicas humanas?' + NUM,
    '¿Cuántas vértebras hay en la región torácica humana?' + NUM,
    'La columna humana, ¿cuántas vértebras torácicas tiene?' + NUM,
  ]),

  // Zoology counts.
  f('patas-insecto', 'zoologia', '6', [
    '¿Cuántas patas tiene un insecto?' + NUM,
    '¿Cuál es el número de patas de un insecto?' + NUM,
    '¿Cuántas patas poseen los insectos?' + NUM,
    'Un insecto, ¿cuántas patas tiene?' + NUM,
  ]),
  f('patas-arana', 'zoologia', '8', [
    '¿Cuántas patas tiene una araña?' + NUM,
    '¿Cuál es el número de patas de una araña?' + NUM,
    '¿Cuántas patas poseen las arañas?' + NUM,
    'Una araña, ¿cuántas patas tiene?' + NUM,
  ]),
  f('alas-mariposa', 'zoologia', '4', [
    '¿Cuántas alas tiene una mariposa?' + NUM,
    '¿Cuál es el número de alas de una mariposa?' + NUM,
    '¿Cuántas alas poseen las mariposas?' + NUM,
    'Una mariposa, ¿cuántas alas tiene?' + NUM,
  ]),
  f('patas-cangrejo', 'zoologia', '10', [
    '¿Cuántas patas tiene un cangrejo?' + NUM,
    '¿Cuál es el número de patas de un cangrejo?' + NUM,
    '¿Cuántas patas poseen los cangrejos?' + NUM,
    'Un cangrejo, ¿cuántas patas tiene?' + NUM,
  ]),
  f('tentaculos-pulpo', 'zoologia', '8', [
    '¿Cuántos tentáculos tiene un pulpo?' + NUM,
    '¿Cuál es el número de tentáculos de un pulpo?' + NUM,
    '¿Cuántos tentáculos poseen los pulpos?' + NUM,
    'Un pulpo, ¿cuántos tentáculos tiene?' + NUM,
  ]),
  f('corazones-pulpo', 'zoologia', '3', [
    '¿Cuántos corazones tiene un pulpo?' + NUM,
    '¿Cuál es el número de corazones de un pulpo?' + NUM,
    '¿Cuántos corazones poseen los pulpos?' + NUM,
    'Un pulpo, ¿cuántos corazones tiene?' + NUM,
  ]),
  f('patas-escorpion', 'zoologia', '8', [
    '¿Cuántas patas tiene un escorpión?' + NUM,
    '¿Cuál es el número de patas de un escorpión?' + NUM,
    '¿Cuántas patas poseen los escorpiones?' + NUM,
    'Un escorpión, ¿cuántas patas tiene?' + NUM,
  ]),
  f('cromosomas-mosca', 'zoologia', '8', [
    '¿Cuántos cromosomas tiene la mosca de la fruta?' + NUM,
    '¿Cuál es el número de cromosomas de Drosophila melanogaster?' + NUM,
    '¿Cuántos cromosomas posee la mosca del vinagre?' + NUM,
    'La mosca de la fruta, ¿cuántos cromosomas tiene?' + NUM,
  ]),
  f('cromosomas-chimpance', 'zoologia', '48', [
    '¿Cuántos cromosomas tiene el chimpancé?' + NUM,
    '¿Cuál es el número de cromosomas de un chimpancé?' + NUM,
    '¿Cuántos cromosomas posee la especie Pan troglodytes?' + NUM,
    'El chimpancé, ¿cuántos cromosomas tiene?' + NUM,
  ]),
  f('cromosomas-perro', 'zoologia', '78', [
    '¿Cuántos cromosomas tiene el perro doméstico?' + NUM,
    '¿Cuál es el número de cromosomas de Canis familiaris?' + NUM,
    '¿Cuántos cromosomas posee un perro?' + NUM,
    'El perro doméstico, ¿cuántos cromosomas tiene?' + NUM,
  ]),

  // Cell organelles.
  f('mitocondria', 'organulos', 'mitocondria', [
    '¿Qué orgánulo produce la mayor parte del ATP celular?' + WORD,
    '¿Qué orgánulo realiza la respiración celular aeróbica?' + WORD,
    '¿Qué estructura celular genera energía en forma de ATP?' + WORD,
    'La energía celular en ATP se produce sobre todo en la...' + WORD,
  ]),
  f('cloroplasto', 'organulos', 'cloroplasto', [
    '¿Qué orgánulo realiza la fotosíntesis en las plantas?' + WORD,
    '¿Qué estructura vegetal contiene clorofila?' + WORD,
    '¿Qué orgánulo capta la luz solar para producir glucosa?' + WORD,
    'La fotosíntesis ocurre en el...' + WORD,
  ]),
  f('ribosoma', 'organulos', 'ribosoma', [
    '¿Qué orgánulo sintetiza las proteínas?' + WORD,
    '¿Qué estructura celular ensambla los aminoácidos?' + WORD,
    '¿Qué orgánulo traduce el ARN mensajero?' + WORD,
    'La síntesis de proteínas ocurre en el...' + WORD,
  ]),
  f('nucleo', 'organulos', 'nucleo', [
    '¿Qué orgánulo contiene el ADN en una célula eucariota?' + WORD,
    '¿Qué estructura celular alberga el material genético?' + WORD,
    '¿Qué orgánulo dirige las actividades de la célula?' + WORD,
    'En una célula eucariota, el ADN está en el...' + WORD,
  ]),
  f('lisosoma', 'organulos', 'lisosoma', [
    '¿Qué orgánulo contiene enzimas para digerir desechos celulares?' + WORD,
    '¿Qué estructura celular degrada materiales mediante enzimas hidrolíticas?' +
      WORD,
    '¿Qué orgánulo actúa como sistema digestivo de la célula?' + WORD,
    'La digestión intracelular ocurre en el...' + WORD,
  ]),
  f('vacuola', 'organulos', 'vacuola', [
    '¿Qué orgánulo almacena agua y nutrientes en la célula vegetal?' + WORD,
    '¿Qué estructura celular mantiene la turgencia de la planta?' + WORD,
    '¿Qué orgánulo ocupa gran parte de la célula vegetal madura?' + WORD,
    'El depósito de agua de la célula vegetal es la...' + WORD,
  ]),
  f('golgi', 'organulos', 'Golgi', [
    '¿Qué orgánulo modifica y empaqueta proteínas destinadas a secreción?' +
      WORD,
    '¿Qué estructura celular forma vesículas de transporte?' + WORD,
    '¿Qué orgánulo recibe proteínas del retículo endoplásmico?' + WORD,
    'El aparato de ... completa el procesamiento de proteínas.' + WORD,
  ]),
  f('peroxisoma', 'organulos', 'peroxisoma', [
    '¿Qué orgánulo degrada el peróxido de hidrógeno?' + WORD,
    '¿Qué estructura celular contiene enzimas oxidativas como la catalasa?' +
      WORD,
    '¿Qué orgánulo participa en la detoxificación de sustancias?' + WORD,
    'La catalasa se encuentra principalmente en el...' + WORD,
  ]),
  f('membrana', 'organulos', 'membrana', [
    '¿Qué estructura rodea la célula y controla el paso de sustancias?' + WORD,
    '¿Qué barrera celular está formada por una bicapa de fosfolípidos?' + WORD,
    '¿Qué estructura delimita el citoplasma?' + WORD,
    'La permeabilidad selectiva es una función de la...' + WORD,
  ]),
  f('pared-celular', 'organulos', 'pared', [
    '¿Qué estructura rígida rodea a las células vegetales?' + WORD,
    '¿Qué cubierta celular contiene celulosa en las plantas?' + WORD,
    '¿Qué estructura da forma y sostén a la célula vegetal?' + WORD,
    'La celulosa forma parte de la...' + WORD,
  ]),

  // Genetics.
  f('adenina-timina', 'genetica', 'timina', [
    '¿Con qué base nitrogenada se empareja la adenina en el ADN?' + WORD,
    '¿Qué base complementa a la adenina en una molécula de ADN?' + WORD,
    'En el ADN, la adenina se une con la...' + WORD,
    '¿Cuál es la base complementaria de la adenina en el ADN?' + WORD,
  ]),
  f('timina-adenina', 'genetica', 'adenina', [
    '¿Con qué base nitrogenada se empareja la timina en el ADN?' + WORD,
    '¿Qué base complementa a la timina en una molécula de ADN?' + WORD,
    'En el ADN, la timina se une con la...' + WORD,
    '¿Cuál es la base complementaria de la timina en el ADN?' + WORD,
  ]),
  f('citosina-guanina', 'genetica', 'guanina', [
    '¿Con qué base nitrogenada se empareja la citosina en el ADN?' + WORD,
    '¿Qué base complementa a la citosina en una molécula de ADN?' + WORD,
    'En el ADN, la citosina se une con la...' + WORD,
    '¿Cuál es la base complementaria de la citosina en el ADN?' + WORD,
  ]),
  f('guanina-citosina', 'genetica', 'citosina', [
    '¿Con qué base nitrogenada se empareja la guanina en el ADN?' + WORD,
    '¿Qué base complementa a la guanina en una molécula de ADN?' + WORD,
    'En el ADN, la guanina se une con la...' + WORD,
    '¿Cuál es la base complementaria de la guanina en el ADN?' + WORD,
  ]),
  f('uracilo', 'genetica', 'uracilo', [
    '¿Qué base nitrogenada reemplaza a la timina en el ARN?' + WORD,
    '¿Qué base propia del ARN se empareja con la adenina?' + WORD,
    '¿Qué nucleótido del ARN no está en el ADN?' + WORD,
    'En el ARN, la adenina se empareja con el...' + WORD,
  ]),
  f('desoxirribosa', 'genetica', 'desoxirribosa', [
    '¿Qué azúcar forma parte del ADN?' + WORD,
    '¿Qué pentosa contiene los nucleótidos del ADN?' + WORD,
    '¿Qué azúcar tiene un átomo de oxígeno menos que la ribosa?' + WORD,
    'El ADN contiene el azúcar llamado...' + WORD,
  ]),
  f('transcripcion', 'genetica', 'transcripcion', [
    '¿Qué proceso copia el ADN en ARN mensajero?' + WORD,
    '¿Cómo se llama la síntesis de ARN a partir de ADN?' + WORD,
    '¿Qué etapa expresa un gen pasando de ADN a ARN?' + WORD,
    'La formación de ARN mensajero se denomina...' + WORD,
  ]),
  f('traduccion', 'genetica', 'traduccion', [
    '¿Qué proceso sintetiza una proteína a partir de ARN mensajero?' + WORD,
    '¿Cómo se llama la lectura del ARN para formar una cadena de aminoácidos?' +
      WORD,
    '¿Qué etapa ocurre en el ribosoma y produce proteínas?' + WORD,
    'La síntesis de proteínas a partir de ARNm se llama...' + WORD,
  ]),
  f('aminoacido', 'genetica', 'aminoacido', [
    '¿Qué unidad básica forma las proteínas?' + WORD,
    '¿Cómo se llama el monómero de una proteína?' + WORD,
    '¿Qué molécula contiene un grupo amino y un grupo carboxilo?' + WORD,
    'Las proteínas están formadas por cadenas de...' + WORD,
  ]),
  f('codon', 'genetica', 'codon', [
    '¿Cómo se llama el triplete de bases que codifica un aminoácido?' + WORD,
    '¿Qué conjunto de tres nucleótidos del ARNm especifica un aminoácido?' +
      WORD,
    '¿Qué unidad del código genético está formada por tres bases?' + WORD,
    'Tres bases del ARNm consecutivas forman un...' + WORD,
  ]),
  f('gen', 'genetica', 'gen', [
    '¿Qué unidad del ADN contiene la información para una proteína?' + WORD,
    '¿Cómo se llama un segmento de ADN con información hereditaria?' + WORD,
    '¿Qué fragmento del genoma se transcribe para dar un producto funcional?' +
      WORD,
    'La unidad funcional de la herencia es el...' + WORD,
  ]),
  f('mitosis', 'procesos', 'mitosis', [
    '¿Qué división celular produce dos células somáticas idénticas?' + WORD,
    '¿Qué proceso divide una célula para crecer y reparar tejidos?' + WORD,
    '¿Qué tipo de división mantiene el número de cromosomas?' + WORD,
    'La división celular de las células somáticas se llama...' + WORD,
  ]),
  f('meiosis', 'procesos', 'meiosis', [
    '¿Qué división celular produce gametos?' + WORD,
    '¿Qué proceso reduce a la mitad el número de cromosomas?' + WORD,
    '¿Qué tipo de división genera óvulos y espermatozoides?' + WORD,
    'La formación de gametos ocurre por...' + WORD,
  ]),
  f('osmosis', 'procesos', 'osmosis', [
    '¿Qué transporte mueve agua a través de una membrana semipermeable?' + WORD,
    '¿Cómo se llama la difusión del agua desde una zona hipotónica a una hipertónica?' +
      WORD,
    '¿Qué proceso explica el paso de agua hacia una célula en solución salina baja?' +
      WORD,
    'El movimiento de agua por una membrana semipermeable es la...' + WORD,
  ]),
  f('apoptosis', 'procesos', 'apoptosis', [
    '¿Cómo se llama la muerte celular programada?' + WORD,
    '¿Qué proceso elimina células dañadas sin inflamar el tejido?' + WORD,
    '¿Qué mecanismo controlado provocar la autodestrucción de una célula?' +
      WORD,
    'La muerte celular programada se denomina...' + WORD,
  ]),
  f('glucosa', 'bioquimica', 'glucosa', [
    '¿Qué monosacárido es la principal fuente de energía celular?' + WORD,
    '¿Qué azúcar simple se produce en la fotosíntesis?' + WORD,
    '¿Qué carbohidrato de seis carbonos usa la célula en la respiración?' +
      WORD,
    'La principal fuente de energía de las células es la...' + WORD,
  ]),
  f('almidon', 'bioquimica', 'almidon', [
    '¿Qué polisacárido almacenan las plantas como reserva de energía?' + WORD,
    '¿Qué carbohidrato de reserva se encuentra en las papas?' + WORD,
    '¿Qué macromolécula vegetal está formada por cadenas de glucosa?' + WORD,
    'La reserva energética de las plantas es el...' + WORD,
  ]),
  f('glucogeno', 'bioquimica', 'glucogeno', [
    '¿Qué polisacárido almacenan los animales en el hígado y músculos?' + WORD,
    '¿Qué carbohidrato de reserva tienen los seres humanos?' + WORD,
    '¿Qué polímero de glucosa se degrada para liberar glucosa en ayunas?' +
      WORD,
    'La reserva de glucosa de los animales es el...' + WORD,
  ]),
  f('fosfolipidos', 'bioquimica', 'fosfolipidos', [
    '¿Qué lípidos forman la bicapa de las membranas celulares?' + WORD,
    '¿Qué moléculas anfipáticas construyen la membrana plasmática?' + WORD,
    '¿Qué tipo de lípido tiene cabeza polar y colas hidrofóbicas?' + WORD,
    'La bicapa celular está hecha de...' + WORD,
  ]),
  f('atp', 'bioquimica', 'ATP', [
    '¿Qué molécula es la moneda energética universal de la célula?' + WORD,
    '¿Qué nucleótido almacena energía en sus enlaces fosfato?' + WORD,
    '¿Qué sigla nombra al trifosfato de adenosina?' + WORD,
    'La molécula que transfiere energía en la célula es el...' + WORD,
  ]),
  f('clorofila', 'bioquimica', 'clorofila', [
    '¿Qué pigmento verde capta la luz en las plantas?' + WORD,
    '¿Qué molécula del cloroplasto absorbe energía luminosa?' + WORD,
    '¿Qué pigmento da el color verde a las hojas?' + WORD,
    'La fotosíntesis depende del pigmento llamado...' + WORD,
  ]),
  f('xilema', 'botanica', 'xilema', [
    '¿Qué tejido vegetal transporta agua y minerales desde la raíz?' + WORD,
    '¿Qué conducto de la planta lleva savia bruta hacia las hojas?' + WORD,
    '¿Qué tejido vegetal está formado por vasos y traqueidas?' + WORD,
    'El transporte ascendente de agua en la planta ocurre por el...' + WORD,
  ]),
  f('floema', 'botanica', 'floema', [
    '¿Qué tejido vegetal transporta azúcares y savia elaborada?' + WORD,
    '¿Qué conducto de la planta distribuye los productos de la fotosíntesis?' +
      WORD,
    '¿Qué tejido vegetal está formado por tubos cribosos?' + WORD,
    'El transporte de azúcares en la planta ocurre por el...' + WORD,
  ]),
  f('estoma', 'botanica', 'estoma', [
    '¿Qué poro de la hoja permite el intercambio de gases?' + WORD,
    '¿Qué estructura foliar regula la entrada de dióxido de carbono?' + WORD,
    '¿Qué abertura con células oclusivas permite transpirar a la planta?' +
      WORD,
    'El intercambio gaseoso en la hoja ocurre en el...' + WORD,
  ]),
  f('raiz', 'botanica', 'raiz', [
    '¿Qué órgano vegetal absorbe agua y minerales del suelo?' + WORD,
    '¿Qué parte de la planta la fija al suelo y toma nutrientes?' + WORD,
    '¿Qué órgano subterráneo de la planta tiene pelos absorbentes?' + WORD,
    'La absorción de agua del suelo ocurre en la...' + WORD,
  ]),
  f('hoja', 'botanica', 'hoja', [
    '¿Qué órgano vegetal realiza la mayor parte de la fotosíntesis?' + WORD,
    '¿Qué parte de la planta contiene cloroplastos y estomas?' + WORD,
    '¿Qué estructura laminar de la planta capta la luz solar?' + WORD,
    'La fotosíntesis ocurre principalmente en la...' + WORD,
  ]),
  f('cuticula', 'botanica', 'cuticula', [
    '¿Qué capa cerosa reduce la pérdida de agua en las hojas?' + WORD,
    '¿Qué cubierta impermeable recubre la epidermis vegetal?' + WORD,
    '¿Qué sustancia cerosa protege las hojas de la desecación?' + WORD,
    'La capa que evita la deshidratación foliar es la...' + WORD,
  ]),
  f('corazon-organo', 'sistemas', 'corazon', [
    '¿Qué órgano bombea la sangre por el cuerpo?' + WORD,
    '¿Qué órgano muscular impulsa la circulación sanguínea?' + WORD,
    '¿Qué órgano tiene cuatro cámaras en el ser humano?' + WORD,
    'La sangre es impulsada por el...' + WORD,
  ]),
  f('pulmones-organo', 'sistemas', 'pulmones', [
    '¿Qué órganos realizan el intercambio de gases en el cuerpo humano?' + WORD,
    '¿Qué órganos toman oxígeno del aire y eliminan dióxido de carbono?' + WORD,
    '¿Qué estructuras esponjosas del tórax permiten respirar?' + WORD,
    'El intercambio gaseoso ocurre en los...' + WORD,
  ]),
  f('rinon-organo', 'sistemas', 'rinon', [
    '¿Qué órgano filtra la sangre y produce orina?' + WORD,
    '¿Qué órgano regula el equilibrio de agua y sales del cuerpo?' + WORD,
    '¿Qué órgano elimina desechos nitrogenados mediante la orina?' + WORD,
    'La filtración de la sangre para formar orina ocurre en el...' + WORD,
  ]),
  f('higado', 'sistemas', 'higado', [
    '¿Qué órgano produce la bilis?' + WORD,
    '¿Qué glándula grande del abdomen metaboliza toxinas y nutrientes?' + WORD,
    '¿Qué órgano almacena glucógeno y procesa fármacos?' + WORD,
    'La bilis es producida por el...' + WORD,
  ]),
  f('pancreas', 'sistemas', 'pancreas', [
    '¿Qué órgano produce la insulina?' + WORD,
    '¿Qué glándula regula la glucosa sanguínea con insulina y glucagón?' + WORD,
    '¿Qué órgano secreta enzimas digestivas al intestino delgado?' + WORD,
    'La insulina es producida por el...' + WORD,
  ]),
  f('estomago', 'sistemas', 'estomago', [
    '¿Qué órgano digiere los alimentos con ácido clorhídrico y pepsina?' + WORD,
    '¿Qué saco muscular recibe el bolo alimenticio del esófago?' + WORD,
    '¿Qué órgano segrega jugo gástrico?' + WORD,
    'La digestión ácida de los alimentos ocurre en el...' + WORD,
  ]),
  f('tendon', 'sistemas', 'tendon', [
    '¿Qué tejido conecta un músculo con un hueso?' + WORD,
    '¿Qué estructura fibrosa transmite la fuerza muscular al hueso?' + WORD,
    '¿Qué tejido resistente une el músculo esquelético al hueso?' + WORD,
    'El músculo se une al hueso mediante el...' + WORD,
  ]),
  f('ligamento', 'sistemas', 'ligamento', [
    '¿Qué tejido conecta un hueso con otro hueso?' + WORD,
    '¿Qué estructura fibrosa estabiliza las articulaciones?' + WORD,
    '¿Qué tejido une los extremos óseos en una articulación?' + WORD,
    'Los huesos de una articulación se unen mediante el...' + WORD,
  ]),
  f('hemoglobina', 'sistemas', 'hemoglobina', [
    '¿Qué proteína transporta oxígeno en la sangre?' + WORD,
    '¿Qué molécula contenida en los glóbulos rojos fija el oxígeno?' + WORD,
    '¿Qué proteína da el color rojo a la sangre?' + WORD,
    'El oxígeno viaja por la sangre unido a la...' + WORD,
  ]),
  f('eritrocitos', 'sistemas', 'eritrocitos', [
    '¿Qué células sanguíneas transportan oxígeno?' + WORD,
    '¿Cómo se llaman los glóbulos rojos?' + WORD,
    '¿Qué células carecen de núcleo en los mamíferos adultos y llevan oxígeno?' +
      WORD,
    'Los glóbulos rojos también se denominan...' + WORD,
  ]),
  f('leucocitos', 'sistemas', 'leucocitos', [
    '¿Qué células sanguíneas defienden al organismo de infecciones?' + WORD,
    '¿Cómo se llaman los glóbulos blancos?' + WORD,
    '¿Qué células del sistema inmune se encuentran en la sangre?' + WORD,
    'Los glóbulos blancos también se denominan...' + WORD,
  ]),
  f('plaquetas', 'sistemas', 'plaquetas', [
    '¿Qué fragmentos celulares forman coágulos sanguíneos?' + WORD,
    '¿Qué componentes de la sangre intervienen en la hemostasia?' + WORD,
    '¿Qué elementos sanguíneos se activan para cerrar heridas?' + WORD,
    'La coagulación depende de las...' + WORD,
  ]),
  f('neurona', 'nervioso', 'neurona', [
    '¿Qué célula transmite impulsos nerviosos?' + WORD,
    '¿Qué unidad funcional del sistema nervioso conduce señales eléctricas?' +
      WORD,
    '¿Qué célula tiene dendritas y axón?' + WORD,
    'El impulso nervioso viaja por la...' + WORD,
  ]),
  f('cerebelo', 'nervioso', 'cerebelo', [
    '¿Qué parte del encéfalo regula el equilibrio y la coordinación?' + WORD,
    '¿Qué estructura del cerebro coordina los movimientos finos?' + WORD,
    '¿Qué región encefálica se sitúa detrás del tronco encefálico y controla la postura?' +
      WORD,
    'La coordinación motriz depende sobre todo del...' + WORD,
  ]),
  f('ovulo', 'reproduccion', 'ovulo', [
    '¿Qué gameto femenino es grande e inmóvil?' + WORD,
    '¿Qué célula reproductora produce el ovario?' + WORD,
    '¿Qué célula femenina se une al espermatozoide en la fecundación?' + WORD,
    'El gameto femenino se llama...' + WORD,
  ]),
  f('espermatozoide', 'reproduccion', 'espermatozoide', [
    '¿Qué gameto masculino es móvil y tiene flagelo?' + WORD,
    '¿Qué célula reproductora produce el testículo?' + WORD,
    '¿Qué célula masculina fecunda al óvulo?' + WORD,
    'El gameto masculino se llama...' + WORD,
  ]),
  f('fecundacion', 'reproduccion', 'fecundacion', [
    '¿Cómo se llama la unión de un óvulo y un espermatozoide?' + WORD,
    '¿Qué proceso forma un cigoto?' + WORD,
    '¿Qué evento inicia el desarrollo de un nuevo individuo?' + WORD,
    'La unión de los gametos se denomina...' + WORD,
  ]),
  f('cigoto', 'reproduccion', 'cigoto', [
    '¿Qué célula se forma al unir un óvulo y un espermatozoide?' + WORD,
    '¿Cómo se llama la primera célula diploide del embrión?' + WORD,
    '¿Qué célula resulta de la fecundación?' + WORD,
    'El embrión comienza como un...' + WORD,
  ]),
  f('aves', 'taxonomia', 'aves', [
    '¿Qué clase de vertebrados tiene plumas?' + WORD,
    '¿Qué grupo animal tiene el cuerpo cubierto de plumas y alas?' + WORD,
    '¿Qué vertebrados son ovíparos y de sangre caliente con pico?' + WORD,
    'Las gallinas y los halcones pertenecen a las...' + WORD,
  ]),
  f('peces', 'taxonomia', 'peces', [
    '¿Qué grupo de vertebrados respira por branquias durante toda su vida?' +
      WORD,
    '¿Qué animales acuáticos tienen escamas y aletas?' + WORD,
    '¿Qué clase de vertebrados es ectotérmica y usa branquias?' + WORD,
    'La trucha y el tiburón pertenecen a los...' + WORD,
  ]),
  f('mamiferos', 'taxonomia', 'mamiferos', [
    '¿Qué clase de vertebrados tiene glándulas mamarias?' + WORD,
    '¿Qué grupo animal alimenta a sus crías con leche?' + WORD,
    '¿Qué vertebrados tienen pelo y son de sangre caliente?' + WORD,
    'Las ballenas y los murciélagos son...' + WORD,
  ]),
  f('hongos', 'taxonomia', 'hongos', [
    '¿A qué reino pertenece la levadura?' + WORD,
    '¿Qué grupo de organismos absorbe nutrientes y tiene pared de quitina?' +
      WORD,
    '¿A qué reino pertenecen los mohos y las setas?' + WORD,
    'La levadura del pan pertenece al reino de los...' + WORD,
  ]),
  f('procariota', 'taxonomia', 'procariota', [
    '¿Qué tipo de célula carece de núcleo definido?' + WORD,
    '¿Cómo se llama una célula sin organelos membranosos?' + WORD,
    '¿Qué organización celular tienen las bacterias?' + WORD,
    'Las bacterias son células de tipo...' + WORD,
  ]),
  f('eucariota', 'taxonomia', 'eucariota', [
    '¿Qué tipo de célula tiene un núcleo con membrana?' + WORD,
    '¿Cómo se llama la célula que posee organelos membranosos?' + WORD,
    '¿Qué organización celular tienen los animales y las plantas?' + WORD,
    'Las células con núcleo verdadero son...' + WORD,
  ]),
]
