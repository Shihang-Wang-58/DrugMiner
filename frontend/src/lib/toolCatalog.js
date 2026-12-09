import {
  Activity,
  Atom,
  BookOpen,
  Box,
  Crosshair,
  Filter,
  FlaskConical,
  LineChart,
  Network,
  Pencil,
  Search,
} from 'lucide-react'

const localize = (isZh, zh, en) => (isZh ? zh : en)

export function getToolGroups(t, isZh) {
  return [
    {
      id: 'prepare',
      stage: '01',
      title: localize(isZh, '探索与结构准备', 'Explore & Prepare'),
      summary: localize(
        isZh,
        '从证据检索到分子与三维结构准备。',
        'Move from evidence discovery to molecule and structure preparation.',
      ),
      tools: [
        {
          id: 'literature',
          icon: BookOpen,
          title: localize(isZh, '生物医学文献检索', 'Biomedical Literature'),
          description: localize(
            isZh,
            '检索 Europe PMC，查看可追溯摘要、引用与参考文献，并导出引文。',
            'Search Europe PMC, inspect traceable evidence and citation relationships, and export records.',
          ),
          href: '/tools/literature',
          iconClass: 'border-emerald-200 bg-emerald-50 text-emerald-700',
          features: localize(
            isZh,
            ['关键词与年份筛选', '引用关系', 'RIS / BibTeX'],
            ['Query filters', 'Citation graph', 'RIS / BibTeX'],
          ),
        },
        {
          id: 'draw',
          icon: Pencil,
          title: localize(isZh, '分子编辑器', 'Molecule Editor'),
          description: localize(
            isZh,
            '使用本地 Ketcher 绘制和导入化学结构，并生成规范 SMILES。',
            'Draw and import chemical structures with local Ketcher and produce canonical SMILES.',
          ),
          href: '/tools/draw',
          iconClass: 'border-cyan-200 bg-cyan-50 text-cyan-700',
          features: localize(
            isZh,
            ['二维绘制', '结构导入', 'SMILES 导出'],
            ['2D drawing', 'Structure import', 'SMILES export'],
          ),
        },
        {
          id: 'validation',
          icon: FlaskConical,
          title: t('tools.validation.title'),
          description: t('tools.validation.description'),
          href: '/tools/validation',
          iconClass: 'border-blue-200 bg-blue-50 text-blue-700',
          features: [
            t('tools.validation.features.smiles'),
            t('tools.validation.features.descriptors'),
            t('tools.validation.features.standardization'),
          ],
        },
        {
          id: 'structure-viewer',
          icon: Box,
          title: localize(isZh, '3D 结构工作台', '3D Structure Workbench'),
          description: localize(
            isZh,
            '查看 PDB 蛋白、用户结构文件与由 SMILES 生成的小分子构象。',
            'View PDB proteins, uploaded structures, and ligand conformers generated from SMILES.',
          ),
          href: '/tools/structure-viewer',
          iconClass: 'border-indigo-200 bg-indigo-50 text-indigo-700',
          features: localize(
            isZh,
            ['Mol* 交互', '多格式结构', '构象生成'],
            ['Mol* interaction', 'Structure formats', 'Conformer generation'],
          ),
        },
      ],
    },
    {
      id: 'model',
      stage: '02',
      title: localize(isZh, '分子表征与建模', 'Model & Understand'),
      summary: localize(
        isZh,
        '比较分子空间、预测性质并训练用户专属模型。',
        'Compare molecular space, predict properties, and train project-specific models.',
      ),
      tools: [
        {
          id: 'similarity',
          icon: Search,
          title: t('tools.similarity.title'),
          description: t('tools.similarity.description'),
          href: '/tools/similarity',
          iconClass: 'border-violet-200 bg-violet-50 text-violet-700',
          features: [
            t('tools.similarity.features.embedding'),
            t('tools.similarity.features.datasets'),
            t('tools.similarity.features.topk'),
          ],
        },
        {
          id: 'ouroboros-similarity',
          icon: Network,
          title: t('tools.ouroborosSimilarity.title'),
          description: t('tools.ouroborosSimilarity.description'),
          href: '/tools/ouroboros-similarity',
          iconClass: 'border-fuchsia-200 bg-fuchsia-50 text-fuchsia-700',
          features: [
            t('tools.ouroborosSimilarity.features.pair'),
            t('tools.ouroborosSimilarity.features.csv'),
            t('tools.ouroborosSimilarity.features.embedding'),
          ],
        },
        {
          id: 'prediction',
          icon: Activity,
          title: t('tools.prediction.title'),
          description: t('tools.prediction.description'),
          href: '/tools/prediction',
          iconClass: 'border-amber-200 bg-amber-50 text-amber-700',
          features: [
            t('tools.prediction.features.caco2'),
            t('tools.prediction.features.lipophilicity'),
            t('tools.prediction.features.solubility'),
          ],
        },
        {
          id: 'qsar',
          icon: LineChart,
          title: t('tools.qsar.title'),
          description: t('tools.qsar.description'),
          href: '/tools/qsar',
          iconClass: 'border-teal-200 bg-teal-50 text-teal-700',
          features: [
            t('tools.qsar.features.upload'),
            t('tools.qsar.features.training'),
            t('tools.qsar.features.metrics'),
          ],
        },
      ],
    },
    {
      id: 'design',
      stage: '03',
      title: localize(isZh, '设计与候选优选', 'Design & Prioritize'),
      summary: localize(
        isZh,
        '生成候选分子，并通过结构与亲和力计算推进优选。',
        'Generate candidates and prioritize them with structure- and affinity-based evaluation.',
      ),
      tools: [
        {
          id: 'generation',
          icon: Atom,
          title: t('tools.generation.title'),
          description: t('tools.generation.description'),
          href: '/tools/generation',
          iconClass: 'border-green-200 bg-green-50 text-green-700',
          features: [
            t('tools.generation.features.denovo'),
            t('tools.generation.features.optimization'),
            t('tools.generation.features.scaffold'),
          ],
        },
        {
          id: 'docking',
          icon: Crosshair,
          title: t('tools.molecularDocking.title'),
          description: t('tools.molecularDocking.description'),
          href: '/tools/docking',
          iconClass: 'border-rose-200 bg-rose-50 text-rose-700',
          features: [
            t('tools.molecularDocking.features.xdock'),
            t('tools.molecularDocking.features.targets'),
            t('tools.molecularDocking.features.report'),
          ],
        },
        {
          id: 'screening',
          icon: Filter,
          title: t('tools.screening.title'),
          description: t('tools.screening.description'),
          href: '/tools/screening',
          iconClass: 'border-orange-200 bg-orange-50 text-orange-700',
          features: [
            t('tools.screening.features.affinity'),
            t('tools.screening.features.ranking'),
            t('tools.screening.features.boltz2'),
          ],
        },
      ],
    },
  ]
}
